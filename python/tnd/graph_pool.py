"""One CUDA-graph memory pool for the graph families that never replay at the same time.

A captured graph keeps every intermediate tensor of its forward at a fixed address
inside a private memory pool (`torch.cuda.graph_pool_handle()`). The pool keeps the
peak of the captures made into it. Until 2026-11-16 each family took its own pool, so
the peaks added up: on one B200 serving DeepSeek-V4-Flash, 6.36 GiB stayed reserved
inside graph pools after `empty_cache` while holding no live tensor.

Two graphs in one pool may write the same addresses. That is safe when (a) they never
run on the GPU at the same time and (b) no graph output that lives in the pool is read
after another graph of the same pool has replayed. The families, and the side of a
step they replay on:

| family | class | side |
|---|---|---|
| ``decode`` | `tnd.cuda_graph.CUDAGraphRunner` (the model runner's decode graphs) | decode |
| ``select`` | `deepseek_v4_runner._SelectGraphs` (V4 decode past `graph_ctx_limit`) | decode |
| ``prefill`` | `deepseek_v4_runner._PrefillGraphs` (V4 first chunks, (B, S) buckets) | prefill |
| ``chunk`` | `deepseek_v4_runner._ChunkGraphs` (V4 chunk 2+) | prefill |

Within one side every replay runs on one stream, one after another, and each replay's
output is copied out before the next replay is enqueued (checked per family when the
pool share was introduced). Across the two sides,
the overlap split (`ModelRunner._forward_overlap`) runs the decode half and the
prefill half on two streams. With the decode half enqueued first (the default) the
prefill half waits for it on the GPU before its first replay
(`V4ForCausalLM._replay_alone`), so the sides never replay at once and all four
families share ONE pool. With ``TND_OVERLAP_DECODE_FIRST=0`` the prefill half is
enqueued first and nothing orders it after the decode half: the sides get one pool
each.

Kept on their own pools: ``select_p`` (the Mega MoE P-bound selecting family, captured
lazily while serving), ``verify`` (the MTP verify graphs, captured lazily while
serving, their drafts read after the step) and the dense L1-C prefill graph runner
(`tnd.prefill_cuda_graph`), which the overlap split may replay on its side stream
(``TND_PREFILL_GRAPH_SIDE_STREAM=1``).

A pool shares its free blocks only with allocations on the stream that freed them, so
every family of a group also captures on one stream: PyTorch's default capture stream
(`torch.cuda.graph.default_capture_stream`), where the model runner's bare
`torch.cuda.graph(...)` calls already capture.

Off under expert or tensor parallelism with peers (`has_peers`): unmeasured there.

ON by default since 2026-11-16; ``TND_GRAPH_POOL_SHARE=0`` gives every family its own
pool, as before. Measured on 1x B200 with DeepSeek-V4-Flash, one run per cell: the KV
pool after the graph captures goes from 491,136 to 821,888 tokens, with the same greedy
text (measured 2026-11-16).
"""
from __future__ import annotations

import contextlib
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

ENV = "TND_GRAPH_POOL_SHARE"

DECODE_SIDE = ("decode", "select")
PREFILL_SIDE = ("prefill", "chunk")
SHARED_FAMILIES = DECODE_SIDE + PREFILL_SIDE


def share_enabled() -> bool:
    """True unless ``TND_GRAPH_POOL_SHARE`` says off (``0``, ``false``, ``off``, ``no``).
    Off, every family takes its own pool exactly as before 2026-11-16."""
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def sides_can_overlap() -> bool:
    """True when a prefill-side replay may run on the GPU while a decode-side graph
    replays: the overlap split is on (`tnd.config.overlap_enabled`) and the decode half
    is enqueued second (``TND_OVERLAP_DECODE_FIRST=0``), so `_replay_alone` has no
    decode stream to wait for. The same parse as `ModelRunner.__init__`."""
    from tnd.config import overlap_enabled
    decode_first = os.environ.get("TND_OVERLAP_DECODE_FIRST", "1") in ("1", "true", "True", "yes")
    return overlap_enabled() and not decode_first


def has_peers() -> bool:
    """True under expert or tensor parallelism with more than one rank. Sharing is
    off there: its graphs hold collectives and no run has measured them in one pool."""
    from tnd.config import ep_world_size, tp_world_size
    return ep_world_size() > 1 or tp_world_size() > 1


def group_of(family: str) -> str | None:
    """The shared pool ``family`` captures into, or None for a pool of its own.

    ``"all"``: the four families of `SHARED_FAMILIES` in one pool. ``"decode"`` /
    ``"prefill"``: one pool per side, when `sides_can_overlap`."""
    if family not in SHARED_FAMILIES or not share_enabled() or has_peers():
        return None
    if sides_can_overlap():
        return "decode" if family in DECODE_SIDE else "prefill"
    return "all"


#: ``(name, device index) -> torch.cuda.Stream``: the streams `stable_stream` made.
_STABLE: dict = {}


def _new_stream(device):
    """A new CUDA stream on ``device`` (None: the current device). Tests replace this."""
    import torch
    return torch.cuda.Stream() if device is None else torch.cuda.Stream(device=device)


def stable_stream(name: str, device=None):
    """The one CUDA stream for ``name`` on ``device``, the same for the whole process.

    WHY. Kernels and libraries keep a buffer per stream they ran on, for the process's
    life: `tnd.kernels.v4_fi_sparse_decode` a 132 MiB workspace set, DeepGEMM's Mega MoE
    gate and step a barrier buffer, the FP8 linears theirs. `torch.cuda.Stream()` hands out
    the next of PyTorch's 32 pooled streams on each call, so a graph warm-up that asks for
    a new stream per bucket runs eagerly on a stream nothing ran on before, and each such
    stream adds those buffers again. A start that measured its memory probe captures every
    decode bucket twice (the probe pool, then the served pool), so it ran on 6 more streams
    than a start whose probe came from the startup cache and kept 0.89 GiB more allocated
    at the KV growth's settle (1x B200, DeepSeek-V4-Flash, 17 against 11 workspace sets;
    measured 2026-11-24). Its KV pool ended
    about 900 blocks smaller. A stream from here is made once per ``name`` and device and
    reused by every later capture, the probe's and the served pool's alike."""
    import torch
    idx = None if device is None else torch.device(device).index
    if idx is None and torch.cuda.is_available():
        idx = torch.cuda.current_device()
    key = (str(name), -1 if idx is None else int(idx))
    s = _STABLE.get(key)
    if s is None:
        s = _STABLE[key] = _new_stream(None if idx is None else torch.device("cuda", int(idx)))
    return s


def stable_streams() -> list:
    """``[(name, device index)]`` of the streams `stable_stream` made so far."""
    return sorted(_STABLE)


def warmup_stream(device=None):
    """The side stream every CUDA-graph warm-up runs its eager forwards on
    (`stable_stream`). Warm-ups are serial: each waits for the current stream before it
    starts and the current stream waits for it before the capture."""
    return stable_stream("warmup", device)


class _Registry:
    """The live ``(pool handle, capture stream)`` of each group, made on first use.

    A handle is renewed, never reused, once the graphs captured into it are gone
    (`reset`) or a capture into it failed (`renew`): PyTorch refuses to begin a
    capture into a pool id whose graphs were all released but whose blocks are not
    freed yet."""

    def __init__(self):
        self._groups: dict = {}
        self._make_handle = None           # tests replace it
        self._make_stream = None
        self.log: list = []                # (group, family) the first time a family joins

    def _handle(self):
        if self._make_handle is not None:
            return self._make_handle()
        import torch
        return torch.cuda.graph_pool_handle()

    def _stream(self, group: str):
        if self._make_stream is not None:
            return self._make_stream(group)
        import torch
        if group == "prefill":
            # the prefill side's own pool, on its own capture stream: the same stream
            # after `reset` (the probe's graphs released), so the served pool's captures
            # run on no stream the probe's did not (`stable_stream`)
            return stable_stream("capture:prefill")
        cs = torch.cuda.graph.default_capture_stream
        if cs is None:
            cs = torch.cuda.graph.default_capture_stream = torch.cuda.Stream()
        return cs

    def get(self, family: str):
        """``(handle, stream)`` for ``family``, or None (its own pool)."""
        group = group_of(family)
        if group is None:
            return None
        ent = self._groups.get(group)
        if ent is None:
            ent = self._groups[group] = {"pool": (self._handle(), self._stream(group)),
                                         "families": []}
            logger.info("CUDA graph pool %r made: families that capture into it share one "
                        "memory pool (%s=1 is set; unset gives each family its own)", group, ENV)
        if family not in ent["families"]:
            ent["families"].append(family)
            self.log.append((group, family))
        return ent["pool"]

    def renew(self, family: str):
        """A new handle for ``family``'s group, the stream kept: a failed capture may
        have left the old pool recording. Graphs already captured keep the old pool.
        Returns the new ``(handle, stream)``, or None when the family has its own pool."""
        group = group_of(family)
        if group is None:
            return None
        ent = self._groups.get(group)
        if ent is None:
            return self.get(family)
        end_recording(ent["pool"][0])
        ent["pool"] = (self._handle(), ent["pool"][1])
        logger.warning("CUDA graph pool %r renewed after a failed %s capture; graphs captured "
                       "before it keep the old pool", group, family)
        return ent["pool"]

    def reset(self) -> None:
        """Forget every group: the graphs captured into them were released (the startup
        probe's graphs, `GenerationModelRunner._release_kv`)."""
        self._groups.clear()

    def families(self) -> dict:
        """group -> the families that captured into it so far."""
        return {g: list(e["families"]) for g, e in self._groups.items()}


REGISTRY = _Registry()


def end_recording(pool, device=None) -> bool:
    """Stop the caching allocator routing allocations into ``pool``.

    `torch.cuda.graph` begins that routing when a capture starts and ends it in
    `capture_end`. When the capture fails, `capture_end` raises before it ends the
    routing, so the pool id stays "recording" in the allocator, and the next capture
    into the same pool -- the next family of a shared pool -- dies with
    ``beginAllocateToPool: already recording to mempool_id`` (1x B200, 2026-11-17: a
    failed chunk-family capture took the select family down with it). Returns True
    when a recording was ended, False when there was none."""
    if pool is None:
        return False
    import torch
    if not torch.cuda.is_available():
        return False
    try:
        dev = torch.cuda.current_device() if device is None else int(device)
        torch._C._cuda_endAllocateToPool(dev, tuple(pool))
        return True
    except Exception:  # noqa: BLE001 -- not recording (the capture ended cleanly), or no device
        return False


# One timed `torch.cuda.graph.__enter__` at a time may swap torch's functions
# (`_EnterTimers`); a second one, on another thread, times its `__enter__` whole.
_SWAP = threading.Lock()


class _EnterTimers:
    """Times the calls `torch.cuda.graph.__enter__` makes before `capture_begin`
    (torch 2.11: ``synchronize``, ``empty_cache``, ``_host_emptyCache``) where they
    already run, by swapping each module attribute for a timing wrapper until the
    capture body starts. Adds no call. Only the swapping thread records; any other
    thread that calls a wrapper meanwhile gets the plain call. Bookkeeping never
    raises into the capture."""

    _NAMES = (("cuda", "synchronize", "sync_ms"), ("cuda", "empty_cache", "free_ms"),
              ("_C", "_host_emptyCache", "host_free_ms"))

    def __init__(self, torch, phases: dict):
        self.torch, self.phases = torch, phases
        self.saved: list = []
        self.owner = threading.get_ident()
        self.locked = False
        self.t0 = time.perf_counter()

    def install(self) -> None:
        """Take the swap lock and swap; without the lock, swap nothing. Separate from
        `__init__` so the caller holds the object, and its `restore`, first."""
        self.locked = _SWAP.acquire(blocking=False)
        if self.locked:
            try:
                for mod, attr, field in self._NAMES:
                    m = getattr(self.torch, mod)
                    if hasattr(m, attr):
                        orig = getattr(m, attr)
                        self.saved.append((m, attr, orig))
                        setattr(m, attr, self._wrap(orig, field))
            except Exception:  # noqa: BLE001 -- untimed rather than a changed capture
                self.restore()
        self.t0 = time.perf_counter()

    def _wrap(self, orig, field: str):
        phases, owner, torch = self.phases, self.owner, self.torch
        frees = field == "free_ms"

        def timed(*a, **k):
            if threading.get_ident() != owner:
                return orig(*a, **k)
            r0 = None
            if frees:
                try:
                    r0 = torch.cuda.memory_reserved()
                except Exception:  # noqa: BLE001
                    r0 = None
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                # the timer and the memory sample fail apart: a failed sample must not
                # cost the time already measured
                try:
                    phases[field] = phases.get(field, 0.0) + (time.perf_counter() - t) * 1e3
                except Exception:  # noqa: BLE001
                    phases[field] = None
                if frees:
                    try:
                        phases["freed_mib"] = (r0 - torch.cuda.memory_reserved()) / 2**20
                    except Exception:  # noqa: BLE001 -- includes r0 None
                        phases["freed_mib"] = None
        return timed

    def restore(self) -> None:
        for m, attr, orig in reversed(self.saved):
            try:
                setattr(m, attr, orig)
            except Exception:  # noqa: BLE001
                pass
        self.saved = []
        if self.locked:
            self.locked = False
            _SWAP.release()

    def entered(self) -> None:
        """The capture body starts: put torch's functions back; the rest of
        `__enter__` (stream switch, `capture_begin`) is ``enter_ms``."""
        self.restore()
        try:
            whole = (time.perf_counter() - self.t0) * 1e3
            timed = sum(self.phases.get(f) or 0.0 for _, _, f in self._NAMES)
            self.phases["enter_ms"] = max(0.0, whole - timed)
        except Exception:  # noqa: BLE001
            self.phases["enter_ms"] = None


@contextlib.contextmanager
def capture(graph, pool=None, stream=None, phases=None, **kwargs):
    """`torch.cuda.graph(graph, pool=, stream=)` that leaves ``pool`` usable when the
    capture fails, whatever made it fail: on any exception the pool's allocator
    recording is ended (`end_recording`) before the exception goes on. Every family
    that may capture into a shared pool captures through here.

    With a ``phases`` dict, the capture's host time is split into it (ms):
    ``sync_ms``, ``free_ms`` (``freed_mib`` beside it), ``host_free_ms``,
    ``enter_ms`` (the rest of `__enter__`), ``record_ms`` (the body) and
    ``instantiate_ms`` (`__exit__`, which is `capture_end`)."""
    import torch
    timers = None
    try:
        if phases is None:
            with torch.cuda.graph(graph, pool=pool, stream=stream, **kwargs):
                yield
        else:
            timers = _EnterTimers(torch, phases)
            timers.install()
            with torch.cuda.graph(graph, pool=pool, stream=stream, **kwargs):
                timers.entered()
                t = time.perf_counter()
                yield
                t1 = time.perf_counter()
                phases["record_ms"] = (t1 - t) * 1e3
            phases["instantiate_ms"] = (time.perf_counter() - t1) * 1e3
    except BaseException:
        if pool is not None:
            ended = end_recording(pool)
            logger.warning("CUDA graph capture failed; the pool's allocator recording %s",
                           "was ended, the pool stays usable" if ended else "had ended")
        raise
    finally:
        if timers is not None:
            timers.restore()


def shared_pool(family: str):
    """``(pool handle, capture stream)`` that ``family`` captures into, or None when it
    takes a pool of its own (`group_of`)."""
    return REGISTRY.get(family)


def renew_shared_pool(family: str):
    """`_Registry.renew` on the process registry."""
    return REGISTRY.renew(family)


def reset_shared_pools() -> None:
    """`_Registry.reset` on the process registry."""
    REGISTRY.reset()


def summary() -> str:
    """One line for the startup log: which families share which pool."""
    fams = REGISTRY.families()
    if not share_enabled():
        return f"CUDA graph pools: one per family ({ENV}=1 shares them)"
    if not fams:
        return "CUDA graph pools: no shared pool used"
    return "CUDA graph pools: " + "; ".join(f"{g}: {', '.join(f)}" for g, f in sorted(fams.items()))
