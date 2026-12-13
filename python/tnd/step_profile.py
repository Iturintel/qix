"""Serve-step wall-clock decomposition — TND_STEP_PROFILE=1.

WHY THIS EXISTS. v71 (docs/PERFORMANCE.md, 2026-09-08, 1xB300) measured the
served V4-Flash step at 175 ms for batch 1 growing to 1591 ms at batch 32 —
a marginal cost of ~46 ms PER SEQUENCE — while v72 measured the model's own
marginal at 5.9 ms/seq. ~40 ms per row per step is therefore spent between
the C++ ServeLoop handing the batch up and the stack's math, and nothing in
the tree can say where. op-level torch.profiler cannot see it (most of it is
plain Python between recorded ops); wall-clock marks can, which is the same
reasoning behind TND_PLAN_PROFILE and TND_OVERLAP_PROFILE.

WHAT IT MEASURES. Call sites record (phase, rows, ms) triples:

    bridge_step      GenerationModelRunner.forward, entry to return — the whole
                     Python bridge step as the C++ engine experiences it. This
                     one includes the sampler and the ``.cpu()`` materialization,
                     so it is an honest end-to-end wall.
    bridge_decode    the same wall, recorded only for pure-decode steps
                     (num_prefills == 0) — the clean regression population.
    bridge_launch    GenerationModelRunner.forward_launch, entry (inside the
                     lock) to return: the host cost of one async step —
                     validation, dispatch, the model's kernel enqueue, the
                     sampler's enqueue and the pinned copies. It does NOT wait
                     for the GPU, so it is a host wall like the sub-phases
                     below, and it CONTAINS bridge_model:
                     ``bridge_launch - bridge_model`` is the runner's own prep
                     outside the model call on the served path.
    bridge_collect   GenerationModelRunner.forward_collect: the host's wait on
                     that step's CUDA event. The one phase on the async path
                     that ends after a device sync, so this is where the step's
                     device time appears. Large bridge_collect = GPU-bound;
                     near zero = the host never caught up with the device.
                     Both carry the same two classified variants as
                     bridge_step: ``_decode`` (num_prefills == 0) and
                     ``_group_prefill`` (an EP convoy step on which ANY rank
                     prefills — what a decode-only rank waits behind).
                     NOTE the two tags overlap in time across slots: with two
                     pinned slots the loop launches step k+1 before collecting
                     step k, so launch+collect per step is that step's
                     occupancy, NOT a partition of wall time. What the loop
                     spends outside the runner is
                     ``wall - sum(bridge_launch) - sum(bridge_collect)``.
                     STEP KINDS. ``<tag>_decode`` and ``<tag>_group_prefill``
                     can hold the same step (a rank that only decodes while a
                     peer prefills). Three more variants cannot: every step is
                     exactly one of ``<tag>_all_decode`` (no rank prefills),
                     ``<tag>_peer_prompt`` (a peer prefills, this rank has no
                     real prompt row) and ``<tag>_own_prompt`` (this rank has
                     a real prompt row; a convoy pad row is not one). See
                     `step_kind`. The launch sections and ``bridge_model``
                     carry the same three variants.
    launch_prep      CONSECUTIVE sections of one ``forward_launch``
    launch_inputs    (`LaunchSplit`), so they sum to ``bridge_launch``.
    launch_model     prep: from the lock to the first input copy (validation,
    launch_sample    plan, window planes, cohort checks). inputs: the step's
    launch_store     host-to-device input copies. model: the model call
                     (``bridge_model`` plus its bookkeeping). sample: logit
                     slicing, grammar, sampler, EOS. store: the last-token
                     store, the pinned copies and the event. A step served by
                     the runner's own decode graph has no input-copy block
                     and records ``launch_graph`` in place of the first four.
                     Host walls: a section that holds a device read shows the
                     device time it waited for.
    bridge_model_gpu device time of the model call, from two CUDA events
                     around it, read on a later step so the mark costs no
                     sync. It starts when the device REACHES the call, so the
                     previous step's kernels are not in it. Set it against
                     ``bridge_launch``: a launch far longer than its own host
                     work, beside a device time of the same size, is a launch
                     that waited for the device.
    bridge_model     the ``self.model(...)`` call inside ``_forward_impl``
                     (rows = sequences). With TND_STEP_PROFILE_SYNC=1,
                     bridge_step minus bridge_model is the runner's own prep
                     cost outside the model call: input prep, plan setup,
                     logits slicing, spec argmax, grammar, sampler and
                     materialization. It does NOT isolate the sampler, and the
                     two phases do not cover the same step populations
                     (graph-replayed and verify steps record bridge_step but
                     not bridge_model) — never mean them against each other.
    tp_publish       TpPublishingForward.__call__ on TP rank 0: the TCP
                     publish round to follower ranks before the forward runs
                     (rows = sequences in the step).

    M3: three host costs per step that no phase above isolated.
    plan             FlashInferDecodeRunner.prepare, entry to return: the CSR
                     build plus FlashInfer's ``wrapper.plan()`` for one decode
                     step (rows = sequences). Host wall. A plan that reads a
                     device tensor back (the paths without ``seq_lens_cpu``)
                     shows the wait for the stream inside it.
    gil_hold         the C++ forward bridge (csrc/server/forward_bridge.cpp)
                     holding the GIL: from the moment ``gil_scoped_acquire``
                     returns to the moment the bridge is about to release it.
                     It contains the Python callback, so it is
                     ``bridge_step`` / ``bridge_launch`` / the collect callback
                     plus the bridge's own dict filling and output parsing.
                     ``gil_hold_step``, ``gil_hold_launch`` and
                     ``gil_hold_collect`` split it by bridge site.
                     ``gil_hold_wait`` is the time ``gil_scoped_acquire`` itself
                     took: how long the driver thread waited for another
                     thread to drop the GIL. Rows: the step's sequences (the
                     collect: the rows it returned). Recorded by
                     `record_gil`, called from C++ only when
                     TND_STEP_PROFILE=1 (read once when the library loads).
    d2h              the blocking device-to-host copies at the end of
                     ``GenerationModelRunner._forward_impl``: the sampled
                     tokens and the finished mask (``.cpu()``), and the top-k
                     logprobs when a request asked for them (rows = sequences).
                     A ``.cpu()`` waits for the stream, so d2h holds the wait
                     for the step's device work, not only the copy of a few
                     hundred bytes. Also recorded per step kind
                     (``d2h_<kind>``) when the launch split knows it. The
                     deferred path (``materialize=False``) copies in its caller
                     and records nothing here.
    graph_replay_gpu device time of one decode CUDA-graph replay
                     (python/tnd/cuda_graph.py), bracketed by CUDA events and
                     read one step later so the mark costs no sync. Rows =
                     sequences in the replayed batch.
    v4_merged        one merged convoy step on this rank (the lockstep ragged
                     forward, every row of the step in one forward): host
                     wall, rows = the rank's real rows. Also recorded per
                     context bin, ``v4_merged_<bin>`` (`merged_step_shape`:
                     the deepest first position of the step's prompt
                     segments), and per fill, ``v4_merged_full`` /
                     ``v4_merged_part`` (real rows against T_group). ms per
                     row of a bin is mean_ms * n / rows_total.
    v4_merged_gpu    device time of the same forward, from two CUDA events,
                     read on a later step (no sync); per context bin too.
    v4_merged_segments  the same wall with rows = the step's prompt segments,
                     so its slope is the cost of one more prompt in a step.
    v4_forward       V4ForCausalLM._forward_paged, entry to return.
    v4_prefill       one eager stack.prefill_paged call (rows = prompt tokens).
    v4_prefill_graph the same prefill work replayed as one captured (B, S)
                     prefill CUDA graph (rows = the group's prompt tokens).
    v4_prefill_chunk one mid-sequence context chunk — a row or band entering
                     at start_pos > 0 (rows = the chunk's tokens).
    v4_decode_stack  the decode-step loop (rows = decode sequences).
    v4_host_other    v4_forward minus the prefill and decode sections — the
                     adapter's own host prep (CSR unpack, index tensors).

    MTP steps (every step with a verify row: V4ForCausalLM._verify_only_step
    when every row verifies, _forward_paged otherwise):
    v4_spec_prompt   the forward of the step's non-verify rows (rows = their
                     token rows). Only steps that carry such rows record it.
    v4_spec_verify   the verify forward, `_decode_pairs` (rows = verify
                     request rows). Every MTP step records it.
    v4_spec_verify_mixed  the same verify forward, mixed steps only.
    v4_spec_step_mixed    the whole step, when it carries prompt rows (rows =
                     prompt token rows, so rows_total / n is the mean prompt
                     tokens per mixed step).
    v4_spec_step_verify_only  the whole step, when every row is a verify row
                     (rows = verify request rows).
    With TND_V4_SPEC_PROFILE=1 these marks wait for the device, so they are
    GPU time; see deepseek_v4_runner._SPEC_PROFILE_SYNC. With TND_STEP_TRACE
    set, each MTP step adds one MTP line to the trace (`trace_mtp_step`, see
    TRACE below) with kind "SM" (mixed), "SV" (verify only) or "SS" (the
    decode half of a split step).

Sub-phases are HOST-side enqueue walls: CUDA work launched inside them may
still be running when the mark is taken. That is the point — the V4 step is
launch-bound (652 ms CPU vs 180 ms CUDA, v67), so the host wall is the object
under investigation. ``graph_replay_gpu`` is the one exception: it is a device
wall from CUDA events. Only ``bridge_step``/``bridge_decode`` (sync path) and
``bridge_collect`` (async path) end after a device sync and may be read as
served latency, unless TND_STEP_PROFILE_SYNC=1 (below) makes every ``now()``
mark a synced device wall.

WHICH PHASES A RUN ACTUALLY HAS depends on the path it served on. The async
serve loop (TND_ASYNC_SCHED) never calls ``GenerationModelRunner.forward``, so
``bridge_step``, ``bridge_decode`` and ``bridge_group_prefill`` are absent from
it and ``bridge_launch``/``bridge_collect`` take their place. A phase list that
assumes the sync names will read empty against a served run — the 2026-11-08
4xB200 run had ``bridge_model`` and no whole-step phase at all, which left
~92 ms of a ~120 ms step attributed to nothing.

WHAT THE AGGREGATE SAYS. Each phase keeps a least-squares fit of ms against
rows, so the printed line answers the v71 question directly:

    [TND_STEP_PROFILE] phase=bridge_decode n=200 mean=312.4ms mean@rows1=175.2ms
        slope=45.8ms/row intercept=170.1ms

slope is the marginal cost per sequence; intercept is the fixed per-step
cost. The phase whose slope carries the ~40 ms is the defect's address.

SHUTDOWN FLUSH. The periodic line prints only every ``every``-th record, so
up to ``every − 1`` records per phase never reach the log, and the final
state dies with the process. ``flush()`` closes that gap. It prints one last
periodic-format line per phase, then exactly one machine-readable line:

    [TND_STEP_PROFILE_JSON] {"phases": {"bridge_decode": {"n": 200, ...}}}

The JSON payload is ``summary_all()``: per phase, ``n``, ``mean_ms``,
``mean_ms_rows1``, ``slope_ms_per_row``, ``intercept_ms``, and ``rows_total``
(the sum of every ``rows`` passed to ``record``). Undefined values are
``null``. serve.py calls ``flush()`` at shutdown — after the driver
drain/join, before EP teardown — so the benchmark harness's log parser gets exact
totals instead of the last periodic line.

DISTRIBUTION. The mean and the fit hide a bimodal phase: a step that costs 8 ms
nine times in ten and 500 ms the tenth reads as ~58 ms. Every phase therefore
also keeps a fixed-size log-spaced histogram (`_bucket`): 244 counters per phase
whatever the run length, one increment per `record`. At shutdown ``flush()``
prints, per phase, one more line and adds four fields to the phase's JSON object:

    [TND_STEP_PROFILE_DIST] phase=bridge_collect n=200 p50=8.06ms p90=8.93ms
        p99=480.20ms max=512.30ms
    "bridge_collect": {"n": 200, ..., "p50_ms": 8.0623, "p90_ms": 8.9337,
        "p99_ms": 480.2, "max_ms": 512.3}

The percentiles are nearest-rank over the histogram. Bucket k covers
[1 us * 1.1^(k-1), 1 us * 1.1^k) and a percentile reads as the bucket's geometric
midpoint, so for any sample from 1 us to 1e7 ms the reported value is within
sqrt(1.1) - 1 = 4.88 % of the true nearest-rank sample. A sample under 1 us reads
as 0 (absolute error under 1 us). ``max`` is exact, and a percentile never reads
above it. The ``[TND_STEP_PROFILE]`` line itself is unchanged: the benchmark harness's
``STEP_RE`` (node/profile_parse.py) anchors at the end of that line, so a field
appended to it would blind that parser.

STEP KINDS. The async loop launches a step in ``forward_launch`` and collects it
in ``forward_collect``. `stamp` (at launch) and `end_step` (at collect) time the
WHOLE step, from the start of ``forward_launch`` to the end of the wait in
``forward_collect``, and file it under its `step_kind`. With two pinned slots the
launch of step k+1 precedes the collect of step k, so this is a step's occupancy
and two steps overlap in time. A step that returns no rows is not filed, as in
`record_bridge`. At shutdown one line and its JSON twin follow:

    [TND_STEP_KINDS] all_decode n=4407 total_s=43.628 p50=9.80ms p90=10.90ms
        p99=21.00ms max=40.20ms decode_rows=140900 | peer_prompt n=... | own_prompt n=...
    [TND_STEP_KINDS_JSON] {"kinds": {"all_decode": {"n": 4407, "total_s": 43.628,
        "p50_ms": ..., "decode_rows": 140900}, ...}}

``decode_rows`` is the sum of ``num_decodes`` over the kind's steps, i.e. the
decode tokens that kind produced. The share of decode tokens that rode in a step
carrying prompt rows is ``(peer_prompt + own_prompt) decode_rows / all kinds'``;
the gap those tokens saw is that kind's step time. ``own_prompt`` counts any
real multi-token row, so a speculative-verify row also files its step there.

TRACE. ``TND_STEP_TRACE=<file>`` writes one JSON line per step as it is
collected, then closes at `flush`. The first line is a header naming the columns;
each step line is one array:

    [t_ms, kind, dec_rows, prompt_rows, prompt_tokens, deepest_start,
     launch_ms, collect_ms, step_ms]

``t_ms`` is the start of ``forward_launch`` in ms since this module was imported
(the process start, to within import time). ``prompt_rows`` and ``prompt_tokens``
count the real multi-token rows (convoy pad rows excluded) and ``deepest_start``
is the deepest first position among them, -1 when there is none or it is not
known. ``launch_ms`` and ``collect_ms`` are the samples of ``bridge_launch`` and
``bridge_collect``; ``step_ms`` is the whole-step time the kinds table counts. A
step on the sync path (``forward``) is one row with ``collect_ms`` 0. A step
from ``forward_launch`` (the async path) adds a tenth element, ``launch_marks``
(`trace_marks`): the launch's sections in ms (``lock``, the wait for the forward
lock before ``t_ms``; then ``bind``, ``grow``, ``tier``, ``fwd``, ``out``) and the
caching allocator's counter deltas (`StepProfile.alloc_delta`). Off by
default: with the variable unset no call site does anything beyond one attribute
check. The file stops growing at `TRACE_MAX_BYTES` (64 MiB, about 1.1 million
steps): the last line says so and one line on stdout says it once.

MTP lines. Under MTP (``--mtp-speculative``) the model's own forward
(`deepseek_v4_runner._forward_paged`, or `_verify_only_step` when every
row verifies) adds a second line for the step, written
before the step line above because the forward ends before the collect. It is
an object, not an array, so a reader of step lines can skip it:

    {"mtp": [t_ms, kind, verify_rows, other_token_rows,
             other_forward_ms, verify_forward_ms, forward_ms]}

The header names these columns under ``mtp_columns``. ``t_ms`` is the start of
that call on the same clock. ``kind`` is "SV" (every row is a verify
row), "SM" (verify rows and prompt rows) or "SS" (the decode half of a step
split over two streams, `GenerationModelRunner._forward_overlap`). ``verify_rows`` counts verify
requests. ``other_token_rows`` counts the token rows of the requests that are
not verify rows: the prompt rows in "SM", the 1-token rows in "SS", 0 in "SV".
``other_forward_ms`` is the forward of those rows, ``verify_forward_ms`` the
verify forward, and ``forward_ms`` the whole call. That call
is the inner part of the step: the step line's ``step_ms`` also holds the input
copies, sampling and the wait for the result. The three times are host clock
readings taken when the kernels are enqueued; with ``TND_V4_SPEC_PROFILE=1``
each waits for the device first. An MTP line is not counted as a step, and it
uses the same byte budget, so a trace of MTP steps holds about half as many
steps. An MTP line is written only inside a served step, one that goes through
``GenerationModelRunner._forward_routed`` (the road of ``forward`` and
``forward_launch``, which write the step line; `StepProfile.served_step`). A step
the runner builds by hand at load (the mixed-route price, the memory probe's
walk and mixed steps) calls ``_forward_impl`` / ``_forward_overlap`` directly,
writes no step line, and so writes no MTP line either: every MTP line has its
step line, except in a step whose forward raised after the model wrote the MTP
line (that step writes no step line). Load-time steps that do go through ``forward_launch`` (the KV-growth
serving steps, the EP serve warm) write both lines, before a ``reset`` line. A
line
``{"reset": true}`` marks `reset`, after which the startup probe's steps end. A
file that cannot be opened or written ends the trace with one stdout line.

Overhead when off: one attribute check per call site. The module is
deliberately torch-free so the arithmetic is testable on any host
(tests/test_step_profile.py).

Env:
    TND_STEP_PROFILE=1        enable (default off)
    TND_STEP_PROFILE_EVERY=N  print cadence per phase, in records (default 50)
    TND_STEP_TRACE=<file>     per-step trace (needs TND_STEP_PROFILE=1; default off);
                              ``{gpu}`` in it is this process's CUDA_VISIBLE_DEVICES
    TND_STEP_PROFILE_SYNC=1   the V4 sub-phase marks (``now()``) wait for the
                              device first, so v4_forward / v4_ragged /
                              v4_lockstep_* include the GPU work they launched,
                              and bridge_step minus them is the post-forward
                              cost (sampler, materialization). Attribution only:
                              the extra syncs serialize host and GPU, so a
                              headline run never sets it. Needs
                              TND_STEP_PROFILE=1; ignored otherwise.
    TND_V4_SPEC_PROFILE=1     the same device wait, but only around the two
                              forwards of a V4 MTP step (v4_spec_*). Needs
                              TND_STEP_PROFILE=1; ignored otherwise.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from contextlib import contextmanager

__all__ = ["StepProfile", "STEP_PROFILE", "LaunchSplit", "DeviceSpans", "step_kind", "trace_path_for",
           "STEP_KINDS", "StepStamp", "prompt_shape", "TRACE_MAX_BYTES"]

STEP_KINDS = ("all_decode", "peer_prompt", "own_prompt")

# The per-phase histogram. Bucket 0 holds samples under HIST_LO_MS; bucket k, for
# k in 1.._HIST_N, holds [LO * G^(k-1), LO * G^k); the last bucket holds every
# sample from LO * G^_HIST_N up (about 1.04e7 ms). A percentile reads as the
# geometric midpoint LO * G^(k - 0.5) of its bucket, so inside the range its
# relative error is at most sqrt(G) - 1 = 4.88 %.
HIST_LO_MS = 1e-3
HIST_GROWTH = 1.1
HIST_TOP_MS = 1e7
_HIST_N = math.ceil(math.log(HIST_TOP_MS / HIST_LO_MS) / math.log(HIST_GROWTH))  # 242
_HIST_SIZE = _HIST_N + 2
_HIST_INV_LO = 1.0 / HIST_LO_MS
_HIST_INV_LN_G = 1.0 / math.log(HIST_GROWTH)

TRACE_MAX_BYTES = 64 << 20
_TRACE_TAIL = 160            # bytes kept free for the line that says the trace stopped
_TRACE_COLUMNS = ("t_ms", "kind", "dec_rows", "prompt_rows", "prompt_tokens",
                  "deepest_start", "launch_ms", "collect_ms", "step_ms")
# The columns of an MTP line, {"mtp": [...]} (the module docstring, "MTP lines").
_TRACE_MTP_COLUMNS = ("t_ms", "kind", "verify_rows", "other_token_rows",
                      "other_forward_ms", "verify_forward_ms", "forward_ms")
_PROC_T0 = time.perf_counter()   # the trace's clock starts when this module loads


def _bucket(ms: float) -> int:
    """The histogram bucket of one sample: a compare, a log, a multiply."""
    if not ms >= HIST_LO_MS:         # also catches NaN
        return 0
    x = math.log(ms * _HIST_INV_LO) * _HIST_INV_LN_G
    return int(x) + 1 if x < _HIST_N else _HIST_N + 1


def _hist_quantile(hist: list, n: int, pct: int, vmax: float) -> float:
    """Nearest-rank percentile ``pct`` of ``n`` samples counted in ``hist``.

    The rank is ``ceil(n * pct / 100)`` in integer arithmetic. The value is the
    geometric midpoint of the bucket that holds that rank, never above the exact
    maximum ``vmax``; the overflow bucket reads as ``vmax``."""
    rank = max(-(-n * pct // 100), 1)
    seen = 0
    for k, count in enumerate(hist):
        seen += count
        if seen >= rank:
            if k == 0:
                return 0.0
            if k > _HIST_N:
                return vmax
            return min(HIST_LO_MS * HIST_GROWTH ** (k - 0.5), vmax)
    return vmax


def _dist(hist: list, n: int, vmax: float) -> dict:
    """p50 / p90 / p99 / max in ms, rounded to 4 places."""
    return {"p50_ms": round(_hist_quantile(hist, n, 50, vmax), 4),
            "p90_ms": round(_hist_quantile(hist, n, 90, vmax), 4),
            "p99_ms": round(_hist_quantile(hist, n, 99, vmax), 4),
            "max_ms": round(vmax, 4)}


def trace_path_for(path: str, env=None) -> str:
    """``TND_STEP_TRACE`` with ``{gpu}`` replaced by this process's ``CUDA_VISIBLE_DEVICES``
    (commas as ``_``), so the copies of one launch (`tnd-serve --layout replicas`, one GPU
    each, one environment) write one trace each instead of one file between them."""
    if "{gpu}" not in path:
        return path
    env = os.environ if env is None else env
    gpu = str(env.get("CUDA_VISIBLE_DEVICES", "") or "all").replace(",", "_")
    return path.replace("{gpu}", gpu)


THREAD_CPU_TOP = 20


def thread_cpu(task_dir: str = "/proc/self/task", top: int = THREAD_CPU_TOP) -> dict | None:
    """CPU seconds this process's threads have used, summed by thread name.

    Read once, at shutdown (``StepProfile.flush``), from each thread's
    ``/proc/self/task/<tid>/stat`` (fields 14 and 15, user and system clock
    ticks). (gpt-oss, 1x H100) was throttled by its
    container's CPU quota in 73 % of periods with OpenMP capped at 5 threads,
    and no log line said which thread used the CPU. Threads are grouped by
    ``comm`` (the kernel's 15-character thread name), so unnamed C++ threads
    share the process name. Returns ``{"threads", "cpu_s", "by_name"}`` with
    the ``top`` names by CPU seconds, or None where ``task_dir`` cannot be read
    (not Linux): None is "not measured", never zero."""
    try:
        tids = os.listdir(task_dir)
    except OSError:
        return None
    try:
        hz = os.sysconf("SC_CLK_TCK")
    except (AttributeError, ValueError, OSError):
        hz = 100
    by_name: dict[str, list] = {}
    seen = 0
    for tid in tids:
        try:
            with open(os.path.join(task_dir, tid, "stat"), encoding="utf-8", errors="replace") as fh:
                raw = fh.read()
        except OSError:
            continue                     # a thread that exited between listdir and open
        open_p, close_p = raw.find("("), raw.rfind(")")
        if open_p < 0 or close_p < open_p:
            continue
        rest = raw[close_p + 1:].split()
        if len(rest) < 13:
            continue
        try:
            ticks = int(rest[11]) + int(rest[12])        # utime, stime: stat fields 14 and 15
        except ValueError:
            continue
        name = raw[open_p + 1:close_p]
        slot = by_name.setdefault(name, [0, 0])
        slot[0] += 1
        slot[1] += ticks
        seen += 1
    if seen == 0:
        return None
    rows = sorted(({"name": n, "threads": c, "cpu_s": round(t / hz, 2)} for n, (c, t) in by_name.items()),
                  key=lambda r: (-r["cpu_s"], r["name"]))
    return {"threads": seen, "cpu_s": round(sum(t for _, t in by_name.values()) / hz, 2), "by_name": rows[:top]}


def step_kind(group_prefill: bool, own_prompt: bool) -> str:
    """Which of the three step kinds one rank's step is. Exactly one holds.

    ``own_prompt``: this rank carries a real multi-token row (a convoy pad row
    is not one). ``group_prefill``: the convoy says some rank prefills. Off the
    convoy ``group_prefill`` is False, so a step is ``own_prompt`` or
    ``all_decode``."""
    if own_prompt:
        return "own_prompt"
    return "peer_prompt" if group_prefill else "all_decode"


def trace_marks(t0: float, marks, alloc: dict | None = None) -> dict:
    """The ``launch_marks`` element (the tenth) of a ``TND_STEP_TRACE`` step line from
    ``forward_launch``: each section of the launch in ms, from consecutive host marks
    ``[(name, t), ...]`` (the first section runs from ``t0``, the call's entry, so
    "lock" is the wait for the forward lock), plus the allocator counter deltas
    (`StepProfile.alloc_delta`). The sections sum to the launch's wall from entry.

    Sections, in order: ``lock``; ``bind`` (batch checks, the step plan, the
    window-plane and request-ring binds); ``grow`` (the KV pool's growth check);
    ``tier`` (the host KV tier); ``fwd`` (the model's launch); ``out`` (the
    last-token store and the output copies)."""
    out, prev = {}, float(t0)
    for name, t in marks:
        out[name] = round((float(t) - prev) * 1e3, 3)
        prev = float(t)
    if alloc:
        out.update(alloc)
    return out


# Context bins of a merged step: (upper bound of the first position, name).
MERGED_CTX_BINS = ((16_384, "ctx_0_16k"), (65_536, "ctx_16k_64k"),
                   (131_072, "ctx_64k_128k"))
MERGED_CTX_TOP = "ctx_128k_up"
MERGED_FULL_AT = 0.75


def merged_step_shape(segs, t_group: int) -> dict:
    """What one rank's merged convoy step holds, from its segment table.

    ``segs``: host ``(lo, hi, start)`` triples, one per sequence, as
    `V4LayerStack.prefill_ragged` takes them. A segment of one row is a decode
    row; its ``start`` is the sequence's length, not a prompt's context, so only
    segments of two rows or more (prompt chunks) set the context bin. The bin is
    the DEEPEST prompt start: attention reads every earlier token, so the
    deepest chunk bounds the step's attention cost.

    Returns ``ctx`` (a bin name), ``fill`` ("full" when the rank's real rows are
    at least `MERGED_FULL_AT` of ``t_group``, else "part"), ``prompt_segments``,
    ``prompt_rows`` and ``rows``."""
    rows = prompt_rows = prompt_segments = 0
    deepest = 0
    for lo, hi, start in segs:
        n = int(hi) - int(lo)
        rows += n
        if n >= 2:
            prompt_segments += 1
            prompt_rows += n
            deepest = max(deepest, int(start))
    ctx = MERGED_CTX_TOP
    for bound, name in MERGED_CTX_BINS:
        if deepest < bound:
            ctx = name
            break
    full = int(t_group) > 0 and rows >= MERGED_FULL_AT * int(t_group)
    return {"ctx": ctx, "fill": "full" if full else "part",
            "prompt_segments": prompt_segments, "prompt_rows": prompt_rows,
            "rows": rows}


def prompt_shape(batch: dict, pad_rows=()) -> tuple:
    """``(prompt_rows, prompt_tokens, deepest_start)`` of one host batch.

    A prompt row is a real row of two tokens or more; ``pad_rows`` (the convoy's
    pad rows, batch row indices) are not real. ``deepest_start`` is the deepest
    first position among the prompt rows (``positions`` at each row's query
    start), -1 when there is no prompt row or ``positions`` is absent. A batch
    this cannot read gives ``(-1, -1, -1)``: an instrument never breaks a step.
    Needs ``query_start_loc`` (and ``positions`` for the start); run only when
    the trace is on."""
    try:
        import numpy as np
        n = int(batch.get("num_reqs", 0) or 0)
        if n <= 0:
            return 0, 0, -1
        qsl = np.asarray(batch["query_start_loc"][:n + 1], dtype=np.int64)
        lens = np.diff(qsl)
        for i in pad_rows:
            if 0 <= i < n:
                lens[i] = 0
        multi = lens > 1
        rows = int(multi.sum())
        if rows == 0:
            return 0, 0, -1
        pos = batch.get("positions")
        deepest = -1 if pos is None else int(np.asarray(pos)[qsl[:n][multi]].max())
        return rows, int(lens[multi].sum()), deepest
    except Exception:  # noqa: BLE001
        return -1, -1, -1


class StepStamp:
    """What `forward_launch` hands `forward_collect` so the collect can file the
    WHOLE step: its start, kind and rows, and (trace only) its prompt shape and
    its launch sections (`trace_marks`). ``launch_ms`` is filled when the launch
    returns."""

    __slots__ = ("t0", "kind", "rows", "dec", "shape", "launch_ms", "marks")

    def __init__(self, t0: float, kind: str | None, rows: int, dec: int,
                 shape: tuple | None):
        self.t0 = t0
        self.kind = kind
        self.rows = rows
        self.dec = dec
        self.shape = shape
        self.launch_ms = 0.0
        self.marks: dict | None = None


class LaunchSplit:
    """Consecutive sections of one ``forward_launch``, so they sum to its wall.

    `cut` closes the section that began at the previous cut (or at the start)
    and names it. Marks come from ``StepProfile.now()``: plain host clocks, or
    device-synced ones under TND_STEP_PROFILE_SYNC=1."""

    def __init__(self, prof: "StepProfile", rows: int, kind: str | None):
        self._prof = prof
        self.rows = int(rows)
        self.kind = kind
        self.cuts = 0
        self._t = prof.now()

    def cut(self, phase: str) -> None:
        t = self._prof.now()
        self._prof.record_kinded(phase, self.rows, (t - self._t) * 1e3, self.kind)
        self._t = t
        self.cuts += 1


class DeviceSpans:
    """Device time of bracketed regions, read without a sync.

    `start` records a CUDA event and `stop` a second one; the pair is read on a
    later `start` (or at flush) once the device has passed the second event.
    The first event's time is when the device REACHES the region, so work
    queued before it is not counted.

    ``event_fn`` builds one timing event (an object with ``record()``,
    ``query()`` and ``elapsed_time(other)``); the default is
    ``torch.cuda.Event(enable_timing=True)`` and is None without CUDA, which
    makes every call a no-op. Tests pass their own."""

    MAX_PENDING = 64

    def __init__(self, prof: "StepProfile", event_fn=None):
        self._prof = prof
        self._event_fn = event_fn
        self._pending: list = []

    def _event(self):
        fn = self._event_fn
        if fn is None:
            torch = sys.modules.get("torch")
            if torch is None or not torch.cuda.is_available():
                return None
            return torch.cuda.Event(enable_timing=True)
        return fn()

    def start(self, phase: str, rows: int, kind: str | None = None):
        """A token for `stop`, or None (profile off, or no CUDA)."""
        if not self._prof.enabled:
            return None
        self.drain()
        try:
            e0 = self._event()
            if e0 is None:
                return None
            e0.record()
        except Exception:  # noqa: BLE001 - an instrument must never break a step
            return None
        return (phase, int(rows), kind, e0)

    def stop(self, token) -> None:
        if token is None:
            return
        try:
            e1 = self._event()
            e1.record()
        except Exception:  # noqa: BLE001
            return
        self._pending.append((*token, e1))
        if len(self._pending) > self.MAX_PENDING:
            del self._pending[0]

    def drain(self) -> None:
        """Record every pair the device has finished; keep the rest."""
        keep = []
        for phase, rows, kind, e0, e1 in self._pending:
            try:
                if not e1.query():
                    keep.append((phase, rows, kind, e0, e1))
                    continue
                self._prof.record_kinded(phase, rows, float(e0.elapsed_time(e1)), kind)
            except Exception:  # noqa: BLE001
                pass
        self._pending = keep


class StepProfile:
    """Per-phase (rows, ms) accumulator with an online least-squares fit.

    Not thread-safe by design: every production call site sits inside
    ``GenerationModelRunner._forward_lock``, and a lock here would put a
    second acquisition on the hot path for a debugging instrument.
    """

    def __init__(self, enabled: bool, every: int = 50, sync: bool = False,
                 sync_fn=None, trace_max_bytes: int = TRACE_MAX_BYTES):
        self.enabled = bool(enabled)
        # A cadence below 1 would divide by zero at the print gate; clamp
        # rather than raise so a typo'd env var degrades to "print always".
        self.every = max(int(every), 1)
        # device-synced marks only when something records them
        self.sync = bool(sync) and self.enabled
        self._sync_fn = _cuda_sync if sync_fn is None else sync_fn
        # per phase: the least-squares sums, the exact max and the histogram
        self._phases: dict[str, dict] = {}
        # per step kind: count, total ms, decode rows, exact max, histogram
        self._kinds: dict[str, dict] = {}
        # TND_STEP_TRACE=<file>: one JSON line per step, written as the step is
        # collected (diagnostic; off by default, bounded by trace_max_bytes).
        self.trace_path = (trace_path_for(os.environ.get("TND_STEP_TRACE", ""))
                           if self.enabled else "")
        self.trace_max_bytes = int(trace_max_bytes)
        self._trace_f = None
        self._trace_bytes = 0
        self._trace_steps = 0
        self._trace_off = False
        # True only inside a served step's forward (`GenerationModelRunner._forward_routed`,
        # the road of `forward` and `forward_launch`, set only while the trace is on).
        # `trace_mtp_step` writes nothing outside one: a step built by hand at load
        # writes no step line, so its MTP line would have no step to belong to.
        self.served_step = False
        self._alloc_last: tuple | None = None
        self.device = DeviceSpans(self)

    # The caching allocator's counters a launch reads under TND_STEP_TRACE: an
    # allocation the cache cannot serve calls cudaMalloc; one the device cannot serve
    # frees every cached block (cudaFree synchronises the device) and retries. A
    # launch that waits on the GPU with no host read in it is one of those.
    ALLOC_KEYS = ("num_alloc_retries", "num_device_alloc", "num_device_free")

    def alloc_delta(self, stats_fn=None) -> dict:
        """The allocator counters' change since the last call, ``{}`` without CUDA.
        ``stats_fn``: the stats source (``torch.cuda.memory_stats`` by default; tests
        pass their own). Diagnostic only: one stats read per traced launch."""
        if stats_fn is None:
            torch = sys.modules.get("torch")
            if torch is None or not torch.cuda.is_available():
                return {}
            stats_fn = torch.cuda.memory_stats
        try:
            st = stats_fn()
        except Exception:  # noqa: BLE001 - an instrument must never break a step
            return {}
        now = tuple(int(st.get(k, 0)) for k in self.ALLOC_KEYS)
        last, self._alloc_last = self._alloc_last, now
        if last is None:
            return {}
        return {k: a - b for k, a, b in zip(self.ALLOC_KEYS, now, last) if a != b}

    def now(self) -> float:
        """`time.perf_counter()`, after a device sync when ``sync`` is on.
        The V4 sub-phases take their start and end marks here."""
        if self.sync:
            self._sync_fn()
        return time.perf_counter()

    def reset(self) -> None:
        """Forget every observation (the startup memory probe's dummy steps are
        not traffic). The trace, which cannot forget a line, marks the point."""
        self._phases.clear()
        self._kinds.clear()
        if self._trace_f is not None:
            self._trace_line(json.dumps({"reset": True, "t_ms": self._t_ms(time.perf_counter())}))

    # -- recording -----------------------------------------------------------

    def record(self, phase: str, rows: int, ms: float) -> None:
        """Add one observation. ``rows`` is the batch dimension the phase's
        cost is suspected to scale with; ``ms`` is its wall-clock cost."""
        if not self.enabled:
            return
        st = self._phases.get(phase)
        if st is None:
            st = self._phases[phase] = {
                "n": 0.0, "sum_r": 0.0, "sum_t": 0.0,
                "sum_rr": 0.0, "sum_rt": 0.0,
                "n1": 0.0, "t1": 0.0,
                "max": 0.0, "h": [0] * _HIST_SIZE,
            }
        r = float(rows)
        t = float(ms)
        st["n"] += 1.0
        st["sum_r"] += r
        st["sum_t"] += t
        st["sum_rr"] += r * r
        st["sum_rt"] += r * t
        if rows == 1:
            st["n1"] += 1.0
            st["t1"] += t
        if t > st["max"]:
            st["max"] = t
        st["h"][_bucket(t)] += 1
        if int(st["n"]) % self.every == 0:
            print(self._line(phase), flush=True)

    @contextmanager
    def timed(self, phase: str, rows: int):
        """Context manager form. Times nothing when disabled."""
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(phase, rows, (time.perf_counter() - t0) * 1e3)

    def record_kinded(self, phase: str, rows: int, ms: float,
                      kind: str | None = None) -> None:
        """`record`, plus the phase's step-kind variant when ``kind`` is given
        (one of `STEP_KINDS`)."""
        self.record(phase, rows, ms)
        if kind:
            self.record(f"{phase}_{kind}", rows, ms)

    def record_gil(self, site: str, rows: int, wait_ms: float, hold_ms: float) -> None:
        """One GIL acquisition by the C++ forward bridge (``site`` is ``step``,
        ``launch`` or ``collect``): ``gil_hold`` and ``gil_hold_<site>`` get
        ``hold_ms``, ``gil_hold_wait`` gets ``wait_ms``. One Python call per
        acquisition, so the bridge pays one call, not three."""
        if not self.enabled:
            return
        self.record("gil_hold", rows, hold_ms)
        self.record("gil_hold_" + site, rows, hold_ms)
        self.record("gil_hold_wait", rows, wait_ms)

    def begin_launch(self, rows: int, kind: str | None = None) -> LaunchSplit | None:
        """A `LaunchSplit` for one ``forward_launch``, or None when off."""
        return LaunchSplit(self, rows, kind) if self.enabled else None

    def record_bridge(self, tag: str, rows: int, ms: float, num_prefills: int = 0,
                      group_prefill: bool = False,
                      own_prompt: bool | None = None) -> None:
        """Record one async-path bridge phase, plus its two classified variants.

        The async serve loop splits a step across ``forward_launch`` and
        ``forward_collect``, so it never reaches
        ``GenerationModelRunner.forward`` and never records that function's
        ``bridge_step`` / ``bridge_decode`` / ``bridge_group_prefill``. Those
        three were the only whole-step phases in the tree, which left the served
        step's cost outside ``bridge_model`` attributed to nothing — on the
        2026-11-08 4xB200 run, 28.2 ms of model time inside a 120.5 ms step.

        The two classifications match ``forward``'s: ``<tag>_decode`` for a
        pure-decode step (``num_prefills == 0``), the clean regression
        population, and ``<tag>_group_prefill`` for an EP convoy step on which
        ANY rank prefills, which is what a decode-only rank waits behind. A step
        with no rows records nothing, as in ``forward``.

        Those two can hold the same step. When the caller says whether this rank
        carries a real prompt row (``own_prompt``; None keeps the two variants
        only), the step also lands in exactly one of ``<tag>_all_decode``,
        ``<tag>_peer_prompt`` and ``<tag>_own_prompt`` (`step_kind`).
        """
        if not rows:
            return
        self.record(tag, rows, ms)
        if not num_prefills:
            self.record(tag + "_decode", rows, ms)
        if group_prefill:
            self.record(tag + "_group_prefill", rows, ms)
        if own_prompt is not None:
            self.record(f"{tag}_{step_kind(group_prefill, own_prompt)}", rows, ms)

    @contextmanager
    def span(self, phase: str, rows: int, kind: str | None = None):
        """Synced context manager form: starts on ``now()`` and records even
        when the body raises. ``kind`` adds the step-kind variant. A failing sync never masks the body's exception
        and never skips the record: a sticky CUDA error inside
        ``synchronize`` degrades that mark to a plain host clock."""
        if not self.enabled:
            yield
            return
        if self.sync:
            try:
                self._sync_fn()
            except Exception:
                pass
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.sync:
                try:
                    self._sync_fn()
                except Exception:
                    pass
            self.record_kinded(phase, rows, (time.perf_counter() - t0) * 1e3, kind)

    # -- reading -------------------------------------------------------------

    def summary(self, phase: str) -> dict | None:
        """n / mean_ms / mean_ms_rows1 / slope_ms_per_row / intercept_ms.

        slope and intercept are ``None`` when the fit is undefined: fewer than
        two observations, or every observation at the same row count (the
        denominator ``n*Σrr − (Σr)²`` is 0 and no per-row cost is inferable).
        """
        st = self._phases.get(phase)
        if st is None or st["n"] == 0:
            return None
        n = st["n"]
        mean = st["sum_t"] / n
        mean1 = (st["t1"] / st["n1"]) if st["n1"] > 0 else None
        denom = n * st["sum_rr"] - st["sum_r"] * st["sum_r"]
        if n < 2 or abs(denom) < 1e-12:
            slope = intercept = None
        else:
            slope = (n * st["sum_rt"] - st["sum_r"] * st["sum_t"]) / denom
            intercept = (st["sum_t"] - slope * st["sum_r"]) / n
        return {
            "n": int(n),
            "mean_ms": mean,
            "mean_ms_rows1": mean1,
            "slope_ms_per_row": slope,
            "intercept_ms": intercept,
        }

    def phases(self) -> list[str]:
        return sorted(self._phases)

    def summary_all(self) -> dict:
        """Every phase's ``summary`` plus ``rows_total`` — the sum of every
        ``rows`` passed to ``record`` — keyed by phase under ``"phases"``.
        This is the payload of the ``[TND_STEP_PROFILE_JSON]`` flush line."""
        phases: dict[str, dict] = {}
        for phase in self.phases():
            s = self.summary(phase)
            if s is None:
                continue
            phases[phase] = {**s, "rows_total": self._phases[phase]["sum_r"],
                             **self.dist(phase)}
        return {"phases": phases}

    def dist(self, phase: str) -> dict | None:
        """p50_ms / p90_ms / p99_ms / max_ms of one phase, from its histogram
        (error bound in the module docstring), or None when it has no sample."""
        st = self._phases.get(phase)
        if st is None or st["n"] == 0:
            return None
        return _dist(st["h"], int(st["n"]), st["max"])

    def flush(self) -> None:
        """Print the final state once, at shutdown.

        One periodic-format ``[TND_STEP_PROFILE]`` line per phase (same format
        as ``record``'s cadence print), then one ``[TND_STEP_PROFILE_DIST]`` line
        per phase, then ``[TND_STEP_KINDS]`` and ``[TND_STEP_KINDS_JSON]`` when a
        step was filed, then one ``[TND_STEP_PROFILE_THREADS]`` line (CPU seconds
        by thread name, ``thread_cpu``) where ``/proc`` is readable, and last
        exactly one ``[TND_STEP_PROFILE_JSON]`` line carrying ``summary_all()``.
        Closes the trace. No-op when disabled or
        when nothing was recorded."""
        if not self.enabled:
            return
        self.device.drain()
        self._trace_close()
        flushed = [p for p in self.phases() if self.summary(p) is not None]
        for phase in flushed:
            print(self._line(phase), flush=True)
        for phase in flushed:
            print(self._dist_line(phase), flush=True)
        if self._kinds:
            print(self._kinds_line(), flush=True)
            print("[TND_STEP_KINDS_JSON] "
                  + json.dumps({"kinds": self.kinds_summary()}, sort_keys=True), flush=True)
        if not flushed:
            return
        threads = thread_cpu()
        if threads is not None:
            print("[TND_STEP_PROFILE_THREADS] " + json.dumps(threads, sort_keys=True), flush=True)
        print("[TND_STEP_PROFILE_JSON] "
              + json.dumps(self.summary_all(), sort_keys=True), flush=True)

    def _line(self, phase: str) -> str:
        s = self.summary(phase)
        assert s is not None  # _line is only called after a record
        f = lambda v, suffix="": ("n/a" if v is None else f"{v:.1f}{suffix}")
        return (
            f"[TND_STEP_PROFILE] phase={phase} n={s['n']} "
            f"mean={s['mean_ms']:.1f}ms "
            f"mean@rows1={f(s['mean_ms_rows1'], 'ms')} "
            f"slope={f(s['slope_ms_per_row'], 'ms/row')} "
            f"intercept={f(s['intercept_ms'], 'ms')}"
        )

    def _dist_line(self, phase: str) -> str:
        d = self.dist(phase)
        assert d is not None  # only called for a phase `_line` printed
        return (f"[TND_STEP_PROFILE_DIST] phase={phase} n={int(self._phases[phase]['n'])} "
                f"p50={d['p50_ms']:.2f}ms p90={d['p90_ms']:.2f}ms "
                f"p99={d['p99_ms']:.2f}ms max={d['max_ms']:.2f}ms")

    # -- step kinds and the trace ---------------------------------------------

    def record_step(self, kind: str, step_ms: float, decode_rows: int) -> None:
        """File one whole step (launch to collect) under its `step_kind`.
        ``decode_rows`` is the step's ``num_decodes``."""
        if not self.enabled:
            return
        k = self._kinds.get(kind)
        if k is None:
            k = self._kinds[kind] = {"n": 0, "sum_ms": 0.0, "dec": 0, "max": 0.0,
                                     "h": [0] * _HIST_SIZE}
        k["n"] += 1
        k["sum_ms"] += step_ms
        k["dec"] += decode_rows
        if step_ms > k["max"]:
            k["max"] = step_ms
        k["h"][_bucket(step_ms)] += 1

    def kinds_summary(self) -> dict:
        """Every kind of `STEP_KINDS`, in that order: ``n``, ``total_s``, the
        step-time percentiles and max in ms, and ``decode_rows``. A kind with no
        step has ``n`` 0 and null times."""
        out = {}
        for kind in STEP_KINDS:
            k = self._kinds.get(kind)
            if k is None or k["n"] == 0:
                out[kind] = {"n": 0, "total_s": 0.0, "p50_ms": None, "p90_ms": None,
                             "p99_ms": None, "max_ms": None, "decode_rows": 0}
                continue
            out[kind] = {"n": k["n"], "total_s": round(k["sum_ms"] / 1e3, 3),
                         **_dist(k["h"], k["n"], k["max"]), "decode_rows": k["dec"]}
        return out

    def _kinds_line(self) -> str:
        f = lambda v: "n/a" if v is None else f"{v:.2f}ms"
        parts = []
        for kind, s in self.kinds_summary().items():
            parts.append(
                f"{kind} n={s['n']} total_s={s['total_s']:.3f} p50={f(s['p50_ms'])} "
                f"p90={f(s['p90_ms'])} p99={f(s['p99_ms'])} max={f(s['max_ms'])} "
                f"decode_rows={s['decode_rows']}")
        return "[TND_STEP_KINDS] " + " | ".join(parts)

    def stamp(self, t0: float, kind: str | None, rows: int, decode_rows: int,
              shape: tuple | None = None) -> "StepStamp | None":
        """A `StepStamp` for a step that starts at ``t0`` (a ``perf_counter``
        value), or None when off. ``shape`` is `prompt_shape`'s tuple, passed
        only when the trace is on."""
        if not self.enabled:
            return None
        return StepStamp(t0, kind, int(rows), int(decode_rows), shape)

    def end_step(self, stamp: "StepStamp | None", collect_start: float,
                 done: float) -> None:
        """Close a step at the end of its collect: file it under its kind (a
        step with no rows is not filed) and write its trace line. ``collect_start``
        and ``done`` are ``perf_counter`` values around the wait."""
        if stamp is None or not self.enabled:
            return
        step_ms = (done - stamp.t0) * 1e3
        if stamp.rows and stamp.kind:
            self.record_step(stamp.kind, step_ms, stamp.dec)
        if self.trace_path:
            self.trace_step(stamp.t0, stamp.kind, stamp.dec, stamp.shape,
                            stamp.launch_ms, (done - collect_start) * 1e3, step_ms,
                            stamp.marks)

    def trace_step(self, t0: float, kind: str | None, decode_rows: int,
                   shape: tuple | None, launch_ms: float, collect_ms: float,
                   step_ms: float, marks: dict | None = None) -> None:
        """Write one trace line (see the module docstring for the columns).
        ``marks`` (`trace_marks`), when given, is the line's tenth element.
        Does nothing when ``TND_STEP_TRACE`` is unset or the trace has stopped."""
        if not self.trace_path or self._trace_off:
            return
        rows, toks, deepest = shape if shape is not None else (-1, -1, -1)
        line = [self._t_ms(t0), kind, int(decode_rows), rows, toks, deepest,
                round(launch_ms, 3), round(collect_ms, 3), round(step_ms, 3)]
        if marks is not None:
            line.append(marks)
        self._trace_line(json.dumps(line, separators=(",", ":")))
        self._trace_steps += 1

    def trace_mtp_step(self, t0: float, kind: str, verify_rows: int,
                       other_token_rows: int, other_forward_ms: float,
                       verify_forward_ms: float, forward_ms: float) -> None:
        """Write one MTP line, ``{"mtp": [...]}`` with the columns
        `_TRACE_MTP_COLUMNS` (the module docstring, "MTP lines"). It is not a
        step: the step's own line counts it. Does nothing when
        ``TND_STEP_TRACE`` is unset, the trace has stopped, or no served step is
        open (`served_step`: a load-time dummy step writes no line)."""
        if not self.trace_path or self._trace_off or not self.served_step:
            return
        self._trace_line(json.dumps(
            {"mtp": [self._t_ms(t0), kind, int(verify_rows), int(other_token_rows),
                     round(other_forward_ms, 3), round(verify_forward_ms, 3),
                     round(forward_ms, 3)]},
            separators=(",", ":")))

    @staticmethod
    def _t_ms(t: float) -> float:
        return round((t - _PROC_T0) * 1e3, 3)

    def _trace_line(self, text: str) -> None:
        """Append one line, opening the file (and writing its header) first. The
        file never passes ``trace_max_bytes``: a line that would is not written,
        and the trace ends with a line that says so."""
        if self._trace_off:
            return
        try:
            if self._trace_f is None:
                self._trace_f = open(self.trace_path, "w", buffering=1, encoding="ascii")
                head = json.dumps({"trace": "tnd_step_trace", "version": 1,
                                   "columns": list(_TRACE_COLUMNS),
                                   "mtp_columns": list(_TRACE_MTP_COLUMNS),
                                   "optional": ["launch_marks"],
                                   "clock": "ms since step_profile import",
                                   # wall-clock seconds at the clock's zero: a line's
                                   # time maps to a benchmark's cell boundaries
                                   "epoch_at_zero": round(
                                       time.time() - (time.perf_counter() - _PROC_T0), 3)},
                                  separators=(",", ":"))
                self._trace_f.write(head + "\n")
                self._trace_bytes += len(head) + 1
            n = len(text) + 1
            if self._trace_bytes + n > self.trace_max_bytes - _TRACE_TAIL:
                self._trace_stop(f"reached {self.trace_max_bytes} bytes after "
                                 f"{self._trace_steps} steps")
                return
            self._trace_f.write(text + "\n")
            self._trace_bytes += n
        except OSError as e:
            self._trace_stop(f"{type(e).__name__}: {e}", write_marker=False)

    def _trace_stop(self, why: str, write_marker: bool = True) -> None:
        """End the trace, say so once on stdout and, if the file is open, in its
        last line."""
        self._trace_off = True
        print(f"[TND_STEP_TRACE] stopped {self.trace_path}: {why}", flush=True)
        f, self._trace_f = self._trace_f, None
        if f is None:
            return
        try:
            if write_marker:
                f.write(json.dumps({"stopped": why}, separators=(",", ":")) + "\n")
        except OSError:
            pass
        finally:
            try:
                f.close()
            except OSError:
                pass

    def _trace_close(self) -> None:
        """Close the file at shutdown. A later step must not reopen it with "w"
        and cut what is there."""
        self._trace_off = True
        f, self._trace_f = self._trace_f, None
        if f is not None:
            try:
                f.close()
            except OSError:
                pass


class ReplaySpans:
    """Device-timed spans (a start/end CUDA event pair each), recorded with no
    host-device sync.

    WHY. ``graph_replay_gpu`` used to read the previous replay's events with
    ``end.synchronize()`` right before the next replay. On the
    async serve loop the next replay is enqueued while the previous one may
    still run, so that call could make the host wait for the GPU on every
    decode step. Here the host only asks ``end.query()``: spans whose end
    event has completed are recorded, the rest stay queued and are asked
    again on the next push.

    Spans complete in stream order, so ``poll`` stops at the first unfinished
    one and loses nothing. When more than ``cap`` spans are queued the oldest
    is dropped, counted in ``dropped`` and recorded as one sample of the phase
    ``<phase>_dropped`` (0 ms), so the loss shows in the profile's output: its
    ``n`` is the number of dropped spans. The host is then ``cap`` replays
    ahead of the device, which the two-slot async loop never reaches.
    Torch-free: any object with ``query()`` and ``elapsed_time(other)`` works.

    Named ``ReplaySpans``, not ``DeviceSpans``: PR #952 adds a different
    ``DeviceSpans`` to this module, and two classes with one name in one
    module leave only the second.
    """

    def __init__(self, profile: "StepProfile", phase: str, cap: int = 8):
        self._profile = profile
        self._phase = phase
        self._cap = max(int(cap), 1)
        self._q: list = []
        self.dropped = 0

    def push(self, start, end, rows: int) -> None:
        self._q.append((start, end, rows))
        if len(self._q) > self._cap:
            _, _, lost_rows = self._q.pop(0)
            self.dropped += 1
            self._profile.record(self._phase + "_dropped", lost_rows, 0.0)
        self.poll()

    def poll(self) -> None:
        q = self._q
        while q:
            start, end, rows = q[0]
            try:
                if not end.query():
                    return
                ms = start.elapsed_time(end)
            except Exception:  # noqa: BLE001 - an instrument never breaks a step
                q.pop(0)
                continue
            q.pop(0)
            self._profile.record(self._phase, rows, ms)

    def pending(self) -> int:
        return len(self._q)


def _cuda_sync() -> None:
    """Wait for the current CUDA device. A no-op when torch was never imported
    or has no CUDA, so this module stays importable and testable without torch."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def _from_env() -> StepProfile:
    return StepProfile(
        enabled=os.environ.get("TND_STEP_PROFILE", "0") == "1",
        every=int(os.environ.get("TND_STEP_PROFILE_EVERY", "50") or 50),
        sync=os.environ.get("TND_STEP_PROFILE_SYNC", "0") == "1",
    )


# Module-level singleton, resolved once at import like TND_PLAN_PROFILE.
# Tests construct their own StepProfile instances rather than mutating this.
STEP_PROFILE = _from_env()
