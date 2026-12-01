"""DeepSeek-V4.1 step profiler: where one forward's time goes, per phase, per rank.

Opt-in, default off. Nothing here runs unless ``TND_V41_PROFILE=1``.

Why this exists: ``TND_TORCH_PROFILE`` (``model_runner``) only fires inside the
dual-stream overlap path, which V4.1 never takes, and ``TND_STEP_PROFILE`` times
the whole bridge step as one number. Neither says whether a 30k-token prompt
spends its time in attention, in the indexer, in the MoE's all-to-all, or in
Python.

Env knobs:

* ``TND_V41_PROFILE=1`` -- phase timers on. Every ``V41PagedRunner.forward``
  writes one JSON line to ``<dir>/v41_profile_r<rank>_<pid>.jsonl``.
* ``TND_V41_PROFILE_DIR`` -- where the lines go (default ``./v41_profile``).
* ``TND_V41_PROFILE_TORCH=<skip>:<count>[:prefill|decode|any]`` -- also run
  ``torch.profiler`` over ``count`` forwards of that kind after skipping
  ``skip`` of them. Writes a Chrome trace and a kernel table per forward. Those
  forwards carry ``"torch_profiled": true``; the profiler's own cost is in
  their numbers, so the summary leaves them out.

What one line holds:

* ``t_wall`` (``time.time()`` at forward start), ``wall_ms`` (the forward, CPU
  clock, ends after a ``torch.cuda.synchronize``) and ``outside_ms`` (CPU time
  from the end of the previous forward to the start of this one: the C++
  scheduler, the EP convoy's rendezvous, sampling, detokenisation).
* The batch: tokens, rows, multi-token rows, the longest row, the furthest
  context position, the EP plan's padded token count.
* ``phases``: ``{path: [gpu_ms, cpu_ms, calls]}``. ``path`` is the nesting of
  timed regions, e.g. ``pass/attention/select/index_scores``. ``gpu_ms`` is the
  GPU-timeline span between the region's start and end events. It includes any
  gap where the GPU sat idle waiting for the CPU to launch the next kernel, so a
  region whose ``gpu_ms`` is close to its ``cpu_ms`` and holds many small ops is
  likely launch-bound; the torch-profiler forwards show the kernel time itself.

The timers add CUDA events (two per region call) and one device sync per
forward. The forward already ends in a host read (``model_runner`` copies the
sampled ids to the CPU), so the sync adds little; the events add a few
microseconds per region call. Compare arms that both ran with the profiler on.
"""
from __future__ import annotations

import functools
import json
import logging
import os
import time
from contextlib import contextmanager

import torch

logger = logging.getLogger(__name__)

ENV = "TND_V41_PROFILE"
DIR_ENV = "TND_V41_PROFILE_DIR"
TORCH_ENV = "TND_V41_PROFILE_TORCH"

# Runner methods timed as regions. Each is called from inside another (or from
# forward), so the path names say where the time sits.
_RUNNER_METHODS = ("_pass", "_pass_packed", "_dummy_pass", "_hashes", "_attention",
                   "_compress", "_select", "_index_scores", "_gather_entries",
                   "_write_entries", "_attention_decode", "_compress_decode",
                   "_select_decode", "_write_entries_decode", "_decode_attend")
# The decode road's methods (TND_V41_DECODE_ROAD=fast) take the reference road's
# names, so one summary row covers a phase whichever road ran it.
_RUNNER_NAMES = {"_pass": "pass", "_pass_packed": "pass", "_dummy_pass": "dummy_pass",
                 "_hashes": "hashes", "_attention": "attention", "_compress": "compress",
                 "_select": "select", "_index_scores": "index_scores",
                 "_gather_entries": "gather_entries", "_write_entries": "write_entries",
                 "_attention_decode": "attention", "_compress_decode": "compress",
                 "_select_decode": "select", "_write_entries_decode": "write_entries",
                 "_decode_attend": "sparse_attn"}
# V41Attention methods. The reference road's attend_and_project calls attend and
# project; the decode road calls project after its own kernel.
_ATTN_METHODS = {"queries": "q_proj", "window_kv": "kv_proj", "attend": "sparse_attn",
                 "project": "o_proj"}
# V41WindowStore methods.
_WINDOW_METHODS = {"write": "window_write", "read_planned": "window_read"}
# tnd._ep_ops functions (V4MoE._forward_ep calls them through the module).
_EP_FUNCS = {"ep_dispatch": "ep_dispatch", "ep_combine": "ep_combine",
             "ep_dummy_dispatch": "ep_dummy"}


def enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(ENV, "0") == "1"


def parse_torch_spec(raw: str):
    """``"<skip>:<count>[:kind]"`` -> ``(skip, count, kind)``; ``""`` -> None."""
    raw = (raw or "").strip()
    if not raw:
        return None
    parts = raw.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"{TORCH_ENV}={raw!r}: expected <skip>:<count>[:prefill|decode|any]")
    skip, count = int(parts[0]), int(parts[1])
    kind = parts[2] if len(parts) == 3 else "any"
    if kind not in ("prefill", "decode", "any") or skip < 0 or count < 0:
        raise ValueError(f"{TORCH_ENV}={raw!r}: expected <skip>:<count>[:prefill|decode|any]")
    return skip, count, kind


class StepProfiler:
    """Region timers for one rank. One JSON line per forward."""

    def __init__(self, out_dir: str, rank: int, torch_spec=None):
        self.rank = rank
        self.cuda = torch.cuda.is_available()
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, f"v41_profile_r{rank}_{os.getpid()}.jsonl")
        self._f = open(self.path, "a", buffering=1)
        self.out_dir = out_dir
        self.step = 0
        self._stack: list[str] = []
        self._recs: list = []           # (path, cpu_ms, start_event, end_event)
        self._active = False
        self._last_end: float | None = None
        self._torch_spec = torch_spec
        self._torch_seen = 0
        self._torch_done = 0

    # ---- regions -------------------------------------------------------------------
    @contextmanager
    def region(self, name: str):
        if not self._active:
            yield
            return
        self._stack.append(name)
        path = "/".join(self._stack)
        ev0 = ev1 = None
        if self.cuda:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        t0 = time.perf_counter()
        # the same path as a torch.profiler annotation, so a trace (or
        # benchmarks/v41_decode_launches.py --stack) charges kernels to the region
        rf = torch.autograd.profiler.record_function(path)
        rf.__enter__()
        try:
            yield
        finally:
            rf.__exit__(None, None, None)
            if ev1 is not None:
                ev1.record()
            self._recs.append((path, (time.perf_counter() - t0) * 1e3, ev0, ev1))
            self._stack.pop()

    def wrap(self, name: str, fn):
        @functools.wraps(fn)
        def timed(*a, **k):
            with self.region(name):
                return fn(*a, **k)
        timed.__v41_profiled__ = True
        return timed

    # ---- one forward ---------------------------------------------------------------
    def _torch_wanted(self, is_prefill: bool) -> bool:
        if self._torch_spec is None:
            return False
        skip, count, kind = self._torch_spec
        if self._torch_done >= count:
            return False
        if kind == "prefill" and not is_prefill or kind == "decode" and is_prefill:
            return False
        self._torch_seen += 1
        return self._torch_seen > skip

    def run_step(self, fn, meta: dict):
        """Runs ``fn()`` (one forward) under the timers; writes its line."""
        t_wall = time.time()
        t0 = time.perf_counter()
        outside_ms = None if self._last_end is None else (t0 - self._last_end) * 1e3
        prof = None
        if self._torch_wanted(meta.get("prefill_tokens", 0) > 0):
            from torch.profiler import ProfilerActivity, profile
            acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.cuda else [])
            prof = profile(activities=acts, record_shapes=False)
            prof.__enter__()
        self._active, self._recs = True, []
        try:
            with self.region("forward"):
                out = fn()
            if self.cuda:
                torch.cuda.synchronize()
        finally:
            self._active = False
            if prof is not None:
                prof.__exit__(None, None, None)
        wall_ms = (time.perf_counter() - t0) * 1e3
        phases: dict = {}
        for path, cpu_ms, ev0, ev1 in self._recs:
            gpu_ms = ev0.elapsed_time(ev1) if ev0 is not None else cpu_ms
            p = phases.setdefault(path, [0.0, 0.0, 0])
            p[0] += gpu_ms
            p[1] += cpu_ms
            p[2] += 1
        rec = {"rank": self.rank, "step": self.step, "t_wall": t_wall,
               "wall_ms": round(wall_ms, 3),
               "outside_ms": None if outside_ms is None else round(outside_ms, 3),
               "torch_profiled": prof is not None, **meta,
               "phases": {k: [round(v[0], 4), round(v[1], 4), v[2]] for k, v in phases.items()}}
        self._f.write(json.dumps(rec) + "\n")
        if prof is not None:
            self._torch_done += 1
            self._write_torch(prof)
        self.step += 1
        self._recs = []
        self._last_end = time.perf_counter()
        return out

    def _write_torch(self, prof) -> None:
        stem = os.path.join(self.out_dir, f"torch_r{self.rank}_s{self.step}")
        try:
            prof.export_chrome_trace(stem + ".trace.json")
        except Exception as e:  # pragma: no cover - a trace is a bonus, not the result
            logger.warning("V4.1 profile: chrome trace not written: %s", e)
        avg = prof.key_averages()
        table = None
        for key in ("self_device_time_total", "self_cuda_time_total", "self_cpu_time_total"):
            try:
                table = avg.table(sort_by=key, row_limit=60)
                break
            except Exception:
                continue
        with open(stem + ".table.txt", "w") as f:
            f.write(table or "")


def batch_meta(token_ids, positions, query_start_loc, plan, slot_mapping=None) -> dict:
    """What the forward was asked to do. Host reads of ``query_start_loc``,
    ``positions`` and ``slot_mapping`` -- the forward reads the first anyway.

    Under the EP convoy a rank with no work gets pad rows (slot -1) so its MoE
    calls match the others'. ``real_*`` count only tokens with a slot: a rank
    whose ``real_tokens`` is 0 did no work of its own this step."""
    T = int(token_ids.shape[0])
    qsl = [0, T] if query_start_loc is None else [int(v) for v in query_start_loc.tolist()]
    lens = [qsl[i + 1] - qsl[i] for i in range(len(qsl) - 1)]
    multi = [n for n in lens if n > 1]
    ctx = int(positions.max()) + 1 if T else 0
    if slot_mapping is not None and T:
        cs = [0] + (slot_mapping.reshape(-1) >= 0).long().cumsum(0).tolist()
        per_row = [cs[qsl[i + 1]] - cs[qsl[i]] for i in range(len(lens))]
    else:
        per_row = list(lens)
    real_pf = sum(r for r, n in zip(per_row, lens) if n > 1)
    return {"tokens": T, "rows": len(lens), "multi_rows": len(multi),
            "real_tokens": sum(per_row), "real_prefill_tokens": real_pf,
            "prefill_tokens": sum(multi), "decode_rows": len(lens) - len(multi),
            "max_row": max(lens) if lens else 0, "max_ctx": ctx,
            "ep_tokens": None if plan is None else int(getattr(plan, "tokens", 0)),
            "ep_has_prefill": None if plan is None else bool(getattr(plan, "has_prefill", False)),
            "one_forward": os.environ.get("TND_V41_ONE_FORWARD", "0") == "1"}


def _rank() -> int:
    for k in ("TND_EP_RANK", "TND_TP_RANK", "RANK"):
        v = os.environ.get(k, "").strip()
        if v:
            return int(v)
    return 0


_EP_PATCHED = False


def _patch_ep_ops(prof: StepProfiler) -> None:
    """Times the EP all-to-all calls. The span of a dispatch or combine includes
    the time this rank waits for the slowest peer to reach the same call."""
    global _EP_PATCHED
    if _EP_PATCHED:
        return
    try:
        from tnd import _ep_ops
    except Exception:  # an EP-less build: nothing to time
        return
    for fn_name, label in _EP_FUNCS.items():
        fn = getattr(_ep_ops, fn_name, None)
        if fn is not None and not getattr(fn, "__v41_profiled__", False):
            setattr(_ep_ops, fn_name, prof.wrap(label, fn))
    _EP_PATCHED = True


def maybe_install(runner, env=None) -> StepProfiler | None:
    """Puts the timers on ``runner`` (a ``V41PagedRunner``) when ``TND_V41_PROFILE=1``.
    Returns the profiler, or None when off. Wraps instance attributes only; the
    classes are untouched, so other runners in the process are unaffected."""
    env = os.environ if env is None else env
    if not enabled(env):
        return None
    prof = StepProfiler(env.get(DIR_ENV, "") or "v41_profile", _rank(),
                        parse_torch_spec(env.get(TORCH_ENV, "")))
    for name in _RUNNER_METHODS:
        setattr(runner, name, prof.wrap(_RUNNER_NAMES[name], getattr(runner, name)))
    for name, label in _WINDOW_METHODS.items():
        setattr(runner.window, name, prof.wrap(label, getattr(runner.window, name)))
    for blk in runner.model.layers:
        if blk.engram is not None:
            blk.engram.forward = prof.wrap("engram", blk.engram.forward)
        blk.ffn.forward = prof.wrap("moe", blk.ffn.forward)
        blk.hc_mixes = prof.wrap("hc_mix", blk.hc_mixes)
        for name, label in _ATTN_METHODS.items():
            setattr(blk.attn, name, prof.wrap(label, getattr(blk.attn, name)))
        comp = getattr(blk.attn, "compressor", None)
        if comp is not None:
            comp.project = prof.wrap("comp_proj", comp.project)
            comp.pool = prof.wrap("comp_pool", comp.pool)
        ix = getattr(blk.attn, "indexer", None)
        if ix is not None:
            ix.queries = prof.wrap("ix_queries", ix.queries)
            ix.score = prof.wrap("ix_score", ix.score)
    _patch_ep_ops(prof)
    logger.info("DeepSeek-V4.1 profile: ON (rank %d, %s%s)", prof.rank, prof.path,
                "" if prof._torch_spec is None else f", torch.profiler {prof._torch_spec}")
    return prof
