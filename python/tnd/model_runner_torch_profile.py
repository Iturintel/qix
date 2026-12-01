"""TND_TORCH_PROFILE=<skip>:<count>[:decode] -- an op-level torch.profiler over prompt-bearing
steps, or over decode-only steps with the ``decode`` suffix.

WHY THIS EXISTS. A prompt-bearing step (a 1,024-token chunk at ~20k context, Qwen3-30B-A3B,
1x H200) costs ~80 ms of GPU. The split of those 80 ms by kernel (attention, MoE, expert
aligner, dense GEMM, small kernels) was only reasoned from code. This module prints the
measured split, to the server log, from one profiler window.

WHAT IT PRINTS (one block, on stderr, once). The block is added to ``server_tnd.log`` because
the autobench launcher merges stderr into stdout.

  1. One line per profiled step: its kind, token and row counts, and the kernel time of its
     range (``kernel_ms``).
  2. One line per labelled range: how many times it ran, how many kernels were launched
     under it, and the summed kernel time.
  3. One kernel table per labelled range, sorted by device time. The ranges are
     ``TND_prompt_half`` and ``TND_decode_graph`` (the two halves of a split step), and
     ``TND_step.whole`` / ``TND_step.prompt_only`` (a step that ran as one forward).
  4. The whole window's ``key_averages`` table, sorted by ``self_cuda_time_total``, with the
     CPU columns kept.

STEP KINDS. ``split`` is a mixed step run as two forwards (the prompt half, then the decode
graph), ``whole`` is a mixed step run as one forward, ``prompt_only`` has no decode rows.
Before 2026-11-22 the window counted only ``split`` steps, so a mixed step the route chooser
(`tnd.mixed_route`) sent down ``whole`` was never profiled. ``skip`` and ``count`` now count
every step with at least one prompt row, whichever route it takes.

DECODE-ONLY WINDOW. ``TND_TORCH_PROFILE=<skip>:<count>:decode`` counts the steps with decode rows
and no prompt row instead, and labels each ``TND_step.decode_only``. It exists because a gpt-oss
decode step on 1x H100 costs about 50 ms of GPU at 5.5 rows, about 10 times its bandwidth floor
(a benchmark run on 2026-11-23), and no
run had split that step by operation. A replayed decode graph hides its kernels from the range,
so run the window with the model's decode graphs off (gpt-oss: ``TND_GPT_OSS_DECODE_GRAPH=0``);
the window table still holds a replay's kernels when the graphs are on.

PROFILER OVERHEAD. The profiler slows the steps it records and the exit waits for the
device. Every time in the block includes that overhead. Do not set the variable in a
benchmark cell whose number you score. ``TND_TORCH_PROFILE=200:3`` is enough: 200 prompt
steps skip the admission ramp, 3 steps give one table.

TWO THINGS THE BLOCK CAN GET WRONG. ``kernel_ms`` is the sum of kernel durations under a
range. Two kernels that overlap on two streams count twice, so a split step's two halves can
add up to more than the step's wall time. And a CUDA-graph replay is not always linked to the
op that launched it: a range whose ``kernels`` count is 0 says so in the block, and the
window table still holds those kernels.

Never raises into the serving step: a failed report is logged and the step goes on.
"""
from __future__ import annotations

import logging
import os
import sys
from collections import defaultdict

logger = logging.getLogger(__name__)

#: rows of every table in the block
TABLE_ROWS = 60
#: kernel and op names are cut to this many characters in the block
NAME_WIDTH = 110

STEP_LABEL = "TND_step"
DECODE_ONLY = "decode_only"
PROMPT_LABEL = "TND_prompt_half"
DECODE_LABEL = "TND_decode_graph"

#: sort keys for the window table, in order of preference. The first is what torch spells
#: ``self_device_time_total`` from 2.4 on; the same fallback order as
#: ``models/deepseek_v41_profile.py:_write_torch``.
_SORT_KEYS = ("self_cuda_time_total", "self_device_time_total", "self_cpu_time_total")


def step_kind(num_decodes: int, route: str) -> str:
    """``prompt_only`` with no decode rows, else the route the step took (``split``/``whole``)."""
    return "prompt_only" if num_decodes <= 0 else route


def _walk(event):
    """``event`` and every CPU-side event launched under it."""
    stack = [event]
    while stack:
        e = stack.pop()
        yield e
        stack.extend(e.cpu_children)


def kernels_under(events, label: str) -> tuple[int, dict]:
    """``(ranges, {kernel name: [calls, microseconds]})`` for every event named ``label``.

    A kernel is listed on the one CPU event that launched it, so walking the range's subtree
    counts each kernel once."""
    ranges, agg = 0, defaultdict(lambda: [0, 0.0])
    for ev in events:
        if ev.name != label:
            continue
        ranges += 1
        for sub in _walk(ev):
            for k in sub.kernels:
                row = agg[k.name]
                row[0] += 1
                row[1] += k.duration
    return ranges, agg


def _kernel_table(label: str, ranges: int, agg: dict, rows: int) -> str:
    total_us = sum(v[1] for v in agg.values())
    head = (f"[TND_TORCH_PROFILE] kernels under {label}: {ranges} range(s), "
            f"{sum(v[0] for v in agg.values())} launches, {total_us / 1e3:.3f} ms, "
            f"top {rows} by device time")
    if not agg:
        return (head + "\n  none attributed: a CUDA-graph replay may not be linked to its "
                "launching op; the window table below still holds its kernels")
    lines = [head, f"  {'ms':>9} {'%':>6} {'calls':>6}  kernel"]
    for name, (calls, us) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:rows]:
        lines.append(f"  {us / 1e3:9.3f} {100.0 * us / total_us:6.1f} {calls:6d}  "
                     f"{name[:NAME_WIDTH]}")
    return "\n".join(lines)


def window_table(prof, rows: int = TABLE_ROWS) -> tuple[str, str]:
    """``(sort key used, table)`` of the window's ``key_averages``: CUDA time first, the CPU
    columns kept. A torch that refuses a key falls to the next one."""
    avg = prof.key_averages()
    last_err = None
    for key in _SORT_KEYS:
        try:
            return key, avg.table(sort_by=key, row_limit=rows,
                                  max_name_column_width=NAME_WIDTH)
        except Exception as e:  # a torch version that has not this key
            last_err = e
    raise RuntimeError(f"no sort key worked for the window table: {last_err}")


def format_report(prof, steps: list, skip: int, device: str = "",
                  rows: int = TABLE_ROWS) -> str:
    """The block for one finished window. ``prof`` is a stopped ``torch.profiler.profile``;
    ``steps`` the dicts `TorchStepProfile.begin_step` recorded, in order."""
    events = list(prof.events())
    what = ("decode-only" if steps and all(s["kind"] == DECODE_ONLY for s in steps)
            else "prompt-bearing")
    out = [f"[TND_TORCH_PROFILE] {len(steps)} {what} steps after {skip} skipped"
           + (f" on {device}" if device else "")
           + "; profiler overhead is inside every time below, do not score a run with it on"]
    marks = sorted((e for e in events if e.name.startswith(STEP_LABEL + ".")),
                   key=lambda e: e.time_range.start)
    for i, st in enumerate(steps):
        timing = ""
        if len(marks) == len(steps):
            _, agg = kernels_under([marks[i]], marks[i].name)
            timing = (f"  kernel_ms={sum(v[1] for v in agg.values()) / 1e3:.3f}"
                      f" cpu_ms={marks[i].cpu_time_total / 1e3:.3f}")
        out.append(f"  step {st['n']}: kind={st['kind']} tokens={st['tokens']} rows={st['rows']} "
                   f"prompt_tokens={st['prompt_tokens']} prompt_rows={st['prompt_rows']} "
                   f"decode_rows={st['decode_rows']} max_seq_len={st['max_seq_len']}{timing}")
    labels = [PROMPT_LABEL, DECODE_LABEL] + [
        f"{STEP_LABEL}.{k}" for k in ("whole", "prompt_only", DECODE_ONLY) if any(s["kind"] == k for s in steps)]
    tables = []
    for label in labels:
        ranges, agg = kernels_under(events, label)
        if ranges:
            tables.append(_kernel_table(label, ranges, agg, rows))
    out.extend(tables)
    key, table = window_table(prof, rows)
    out.append(f"[TND_TORCH_PROFILE] whole window, key_averages sorted by {key}, top {rows} rows")
    out.append(table)
    return "\n".join(out)


class TorchStepProfile:
    """The window state of one runner. ``from_env`` builds it; the runner calls
    ``begin_step`` before a step's forward and ``end_step`` after it, and drops the object
    when ``end_step`` (or ``abort``) says the window is over."""

    def __init__(self, skip: int, count: int, device: str = "", decode: bool = False):
        self.skip, self.count, self.device = skip, count, device
        self.decode = decode        # count decode-only steps instead of prompt-bearing ones
        self.seen = 0               # counted steps seen so far
        self.steps: list = []       # the steps inside the window
        self._prof = None
        self._range = None

    @classmethod
    def from_env(cls, device: str = "", env=None):
        """``TorchStepProfile`` for ``TND_TORCH_PROFILE=<skip>:<count>[:decode]``, None when
        unset or malformed (a malformed value is logged: a silent no-op looks like a profile
        that found nothing)."""
        spec = str((os.environ if env is None else env).get("TND_TORCH_PROFILE", "")).strip()
        if not spec:
            return None
        try:
            parts = spec.split(":")
            if len(parts) not in (2, 3) or (len(parts) == 3 and parts[2] != "decode"):
                raise ValueError("the third field, when given, must be 'decode'")
            skip, count = int(parts[0]), int(parts[1])
            if skip < 0 or count < 1:
                raise ValueError("skip must be >= 0 and count >= 1")
        except ValueError as e:
            logger.warning("TND_TORCH_PROFILE=%r ignored: want <skip>:<count>[:decode] (%s)",
                           spec, e)
            return None
        decode = len(parts) == 3
        logger.warning(
            "TND_TORCH_PROFILE=%s: torch.profiler will record %d %s steps after %d; it adds "
            "profiler overhead, do not use it in a scored benchmark cell",
            spec, count, "decode-only" if decode else "prompt-bearing", skip)
        return cls(skip, count, device, decode=decode)

    @property
    def recording(self) -> bool:
        return self._prof is not None

    def begin_step(self, batch: dict, kind: str) -> bool:
        """True when this step is inside the window: the profiler is running and a range named
        for ``kind`` is open. The default window counts steps with a prompt row; the decode
        window counts steps with decode rows and no prompt row, and names them
        ``decode_only``."""
        npf = int(batch.get("num_prefills", 0) or 0)
        if self.decode:
            if npf > 0 or int(batch.get("num_decodes", 0) or 0) <= 0:
                return False
            kind = DECODE_ONLY
        elif npf <= 0:
            return False
        self.seen += 1
        if self.seen <= self.skip:
            return False
        from torch.profiler import ProfilerActivity, profile, record_function
        if self._prof is None:
            self._prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            self._prof.__enter__()
        nt = int(batch.get("num_tokens", 0) or 0)
        nd = int(batch.get("num_decodes", 0) or 0)
        self.steps.append({
            "n": self.seen, "kind": kind, "tokens": nt,
            "rows": int(batch.get("num_reqs", 0) or 0), "prompt_tokens": nt - nd,
            "prompt_rows": npf, "decode_rows": nd,
            "max_seq_len": int(batch.get("max_seq_len", 0) or 0)})
        self._range = record_function(f"{STEP_LABEL}.{kind}")
        self._range.__enter__()
        return True

    def labelled(self, name: str, fn):
        """``fn`` run inside a profiler range ``name`` while the window records; ``fn``
        itself otherwise, so a step outside the window pays nothing."""
        if not self.recording:
            return fn
        from torch.profiler import record_function

        def run():
            with record_function(name):
                return fn()
        return run

    def end_step(self) -> bool:
        """Close the step's range. After the last step of the window: wait for the device,
        stop the profiler, print the block. True when the window is over."""
        if self._range is not None:
            self._range.__exit__(None, None, None)
            self._range = None
        if len(self.steps) < self.count:
            return False
        try:
            self._sync()
            self._prof.__exit__(None, None, None)
            text = format_report(self._prof, self.steps, self.skip, self.device)
            print(text, file=sys.stderr, flush=True)
        except Exception:
            logger.exception("TND_TORCH_PROFILE: the report failed; serving goes on")
        self._prof = None
        return True

    def abort(self) -> None:
        """A step raised inside the window: stop the profiler without a report."""
        if self._range is not None:
            try:
                self._range.__exit__(None, None, None)
            except Exception:
                logger.exception("TND_TORCH_PROFILE: closing the step range failed")
            self._range = None
        if self._prof is not None:
            try:
                self._prof.__exit__(None, None, None)
            except Exception:
                logger.exception("TND_TORCH_PROFILE: stopping the profiler failed")
            self._prof = None

    @staticmethod
    def _sync() -> None:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()

