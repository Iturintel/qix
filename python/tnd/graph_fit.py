"""Graph-hit counts and replay timing.

GRAPH_HITS   For each kind of forward -- decode, first chunk, later chunk, mixed -- how many
             ran as a captured graph and how many ran eagerly, and the sizes that arrived.
             Always on: one dict update per forward. Printed at shutdown (`flush`), one line
             per kind and one JSON line. On 2026-10-15 (1xB300, V4-Flash, contract c16) 0 of
             236 later chunks and 2 of 141 first chunks replayed a graph while every log said
             "captured"; nothing counted it.

time_replays The median device ms of a replay, for the load-time prices the graph planner
             is seeded with.

The arithmetic that chose covers, fitted costs and picked new sizes moved to C++
(csrc/core/graph_planner.{h,cpp} §10).

Torch-free except `time_replays` (tests/test_graph_fit.py).
"""
from __future__ import annotations

import json
import os
from collections import Counter

__all__ = ["GraphHits", "GRAPH_HITS", "LockstepRefusals", "LOCKSTEP_REFUSALS",
           "time_replays"]

KINDS = ("decode", "first_chunk", "later_chunk", "mixed")


class GraphHits:
    """Per kind: forwards replayed as a graph, forwards run eagerly, and a histogram of
    the sizes that arrived (rows for decode, tokens for a chunk, step tokens for mixed).

    Not thread-safe: every call site sits inside the model runner's forward lock."""

    def __init__(self):
        self._n: dict[str, list[int]] = {}
        self._sizes: dict[str, Counter] = {}
        self._why: dict[str, Counter] = {}

    def record(self, kind: str, graph: bool, size: int | None = None,
               why: str | None = None) -> None:
        """``why``: for an eager forward, the reason no graph replayed it (e.g.
        ``priced_eager``, ``no_recording``, ``past_context_bucket``)."""
        n = self._n.setdefault(kind, [0, 0])
        n[0 if graph else 1] += 1
        if size is not None:
            self._sizes.setdefault(kind, Counter())[int(size)] += 1
        if not graph:
            self._why.setdefault(kind, Counter())[why or "unattributed"] += 1

    def reset(self) -> None:
        self._n.clear()
        self._sizes.clear()
        self._why.clear()

    def sizes(self, kind: str) -> Counter:
        return self._sizes.get(kind, Counter())

    def summary(self, top: int = 16) -> dict:
        out = {}
        for kind in sorted(self._n, key=lambda k: (KINDS.index(k) if k in KINDS else 99, k)):
            g, e = self._n[kind]
            sz = self._sizes.get(kind, Counter())
            out[kind] = {"graph": g, "eager": e, "distinct_sizes": len(sz),
                         "top_sizes": [[s, c] for s, c in sz.most_common(top)],
                         "eager_why": dict(self._why.get(kind, Counter()).most_common())}
        return out

    def flush(self, out=print) -> None:
        """One `[TND_GRAPH_HITS]` line per kind, then one `[TND_GRAPH_HITS_JSON]` line.
        Nothing when no forward was counted."""
        s = self.summary()
        if not s:
            return
        for kind, v in s.items():
            tot = v["graph"] + v["eager"]
            top = " ".join(f"{a}:{b}" for a, b in v["top_sizes"][:8])
            why = " ".join(f"{a}:{b}" for a, b in v["eager_why"].items())
            out(f"[TND_GRAPH_HITS] kind={kind} graph={v['graph']} of {tot} "
                f"({100.0 * v['graph'] / max(tot, 1):.1f}%) eager={v['eager']} "
                f"sizes(top)={top} eager_why={why or '-'}")
        out("[TND_GRAPH_HITS_JSON] " + json.dumps(s, sort_keys=True))


GRAPH_HITS = GraphHits()


class LockstepRefusals:
    """Opt-in refusal counter for the EP convoy's 1-token lockstep graph
    (`V4ForCausalLM._lockstep_single_graph`, plan P1 observability).

    On: `TND_V4_REFUSAL_COUNTER=1` -- every refusal records (reason, count), a
    replay records a hit; `flush` prints one `[TND_V4_LOCKSTEP_REFUSALS]` line and
    one JSON line, the same shape as `GRAPH_HITS.flush`. Off: `record`, `hit` and
    `flush` do nothing, so the served path is unchanged."""

    def __init__(self, on: bool | None = None):
        self._pin = on
        self._refusals: Counter = Counter()
        self._hits = 0

    @property
    def _on(self) -> bool:
        if self._pin is not None:
            return self._pin
        # Read per call, not at import: serving exports the flag before the
        # engine loads, tests set it inside a fixture on an imported module.
        return os.environ.get("TND_V4_REFUSAL_COUNTER", "") == "1"

    def record(self, why: str) -> None:
        if self._on:
            self._refusals[why] += 1

    def hit(self) -> None:
        if self._on:
            self._hits += 1

    def counts(self) -> dict:
        return dict(self._refusals)

    def hits(self) -> int:
        return self._hits

    def reset(self) -> None:
        self._refusals.clear()
        self._hits = 0

    def flush(self, out=print) -> None:
        if not self._on or (not self._refusals and not self._hits):
            return
        why = " ".join(f"{a}:{b}" for a, b in sorted(self._refusals.items()))
        out(f"[TND_V4_LOCKSTEP_REFUSALS] hits={self._hits} "
            f"refusals={why or '-'}")
        out("[TND_V4_LOCKSTEP_REFUSALS_JSON] " + json.dumps(
            {"enabled": True, "hits": self._hits, "refusals": dict(self._refusals)},
            sort_keys=True))


LOCKSTEP_REFUSALS = LockstepRefusals()


def time_replays(fn, reps: int = 3, gpu: bool = False) -> float:
    """Median device ms of ``fn()`` over ``reps`` timed calls after one untimed call,
    CUDA events on the current stream. ``fn`` must be safe to repeat (a replay with
    every row a dummy).

    ``gpu`` True (a graph replay): each timed call is a `tnd.gpu_timing.gpu_ms` sample, one
    replay behind a pre-roll, so host launch gaps stay out at the cost of the pre-roll (2 ms
    first) and no extra replay. False (an eager forward): one call
    between two events, the host's launch cost included -- the cost the eager road pays while
    serving; reported to `tnd.gpu_timing.watch` as an ``eager`` timing."""
    import torch
    from tnd import gpu_timing
    fn()
    if gpu:
        ms = sorted(gpu_timing.gpu_ms(fn, 1, warm=False, size=False).ms for _ in range(max(1, reps)))
        return ms[len(ms) // 2]
    ms = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ms.append(e0.elapsed_time(e1))
    ms.sort()
    gpu_timing.note(gpu_timing.Timing(ms[len(ms) // 2], None, "eager", calls=1))
    return ms[len(ms) // 2]
