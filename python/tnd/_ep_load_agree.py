"""tnd._ep_load_agree — load-time decisions the ranks of one EP group agree on.

Expert parallelism (EP): one model, its experts split over several GPUs. Each
rank is one process with its own requests, scheduler and KV pool. Every rank
must make the same MoE exchanges in the same order with the same size
(LOCKSTEP-M, ``csrc/distributed/ep_dispatcher.h``).

The rule this module serves (the round-2-under-EP design
§1, composition rule 2): a load-time decision must be the same on every rank if
and only if it changes an exchange's size, the number of exchanges in a step, or
the set of graph buckets ``T_group`` rounds to. Rank-local compute and storage
may differ. A decision that changes none of those may still be agreed when
unequal values cost time (the depth caps, below).

Every function here is a collective: every rank must call it, in the same
order, whatever its own inputs are. A rank with nothing to say still calls it
with an empty input. Each one rides the dispatcher's byte all-to-all
(``tnd._ep_ops.all_to_all_bytes``, through ``tnd._ep_runner._dispatcher_exchange``):
an ``exchange(int32 tensor) -> [world, *shape] int32 tensor`` that returns every
rank's tensor in rank order. Tests pass an in-process fake.

What is agreed, and where it is called:

- `agree_walk_continue` / `agree_all_ok`: the startup memory probe's context
  walk (`GenerationModelRunner._walk_context`). Its forwards exchange with the
  peers, so every rank must walk the same chunks: a rank stops only when every
  rank's peak stopped rising, and a pool that does not fit on one rank is
  halved on every rank.
- `agree_lanes_compact`: the KV lanes' storage formats
  (`GenerationModelRunner._decide_kv_lanes`). A rank that changes a lane's
  format rebuilds its probe pool and runs one more forward to bind it, so the
  ranks must decide alike: a lane is stored compactly only when every rank's
  checks passed.
- `agree_depth_cap_seeds`: the prompt-row caps seeded at load from the walk
  (`tnd.serve.seed_prefill_depth_caps`). Each rank measured its own walk; the
  ranks learn every rank's seeds, so per start position the smallest row count
  wins. Unequal tables are not a correctness bug (each rank schedules alone),
  but the ranks would cut one prompt into different chunk sizes while every
  rank pads its step to the largest.
- `agree_min`: one integer, the smallest wins (``--max-num-seqs auto``, which
  is derived from each rank's pool and bounds the bucket list the convoy
  rounds ``T_group`` to).
- `agree_buckets`: the decode graph buckets every rank captured, the list the
  convoy rounds ``T_group`` to (`tnd.serve.export_convoy_buckets`).
- `agree_barrier`: no value, only "every rank is here". Called before the decode
  graph warmup (`GenerationModelRunner._setup_graphs`), whose first forward runs
  a cross-rank kernel: DeepGEMM's MegaMoE waits for its peers on the device and
  traps after a few seconds ("DeepGEMM grid sync timeout"). The ranks map their
  KV pools at different speeds (4-82 s apart on a 4x B300, autobench runs
  ), so without the barrier the first rank
  into the warmup timed out and the server died at start-up.
- `ranks_on_this_node`: how many ranks share this node's RAM (the host-RAM
  tier sizes its share from it, `tnd.kv_host_tier.resolve_host_tier_bytes`).
"""
from __future__ import annotations

import hashlib
import logging
import os
import socket

logger = logging.getLogger(__name__)


def load_exchange(dispatcher):
    """The byte all-to-all of ``dispatcher`` as an ``exchange`` callable, or
    None when there is no peer: no dispatcher, or a group of one rank."""
    if dispatcher is None:
        return None
    try:
        world = int(dispatcher.world_size())
    except Exception:  # noqa: BLE001 -- a dispatcher without the method has no peers here
        return None
    if world < 2:
        return None
    from tnd._ep_runner import _dispatcher_exchange
    return _dispatcher_exchange(dispatcher, world)


def runner_exchange(runner):
    """`load_exchange` of a runner's EP dispatcher (``runner._ep_dispatcher``)."""
    return load_exchange(getattr(runner, "_ep_dispatcher", None))


def _rows(exchange, values, device) -> list:
    """Every rank's ``values`` (a list of ints), in rank order."""
    import torch
    t = torch.tensor([int(v) for v in values], dtype=torch.int32, device=device)
    return [[int(x) for x in row] for row in exchange(t).tolist()]


def agree_setting(exchange, name: str, value: int, device) -> None:
    """Raise on every rank when the ranks hold different values of ``name``
    (an environment switch that decides whether a later collective runs)."""
    got = [r[0] for r in _rows(exchange, [value], device)]
    if any(v != got[0] for v in got):
        per_rank = ", ".join(f"rank {p}: {v}" for p, v in enumerate(got))
        raise RuntimeError(
            f"EP load agreement: the ranks disagree on {name} ({per_rank}). The ranks "
            f"must make the same load-time exchanges, so set {name} the same on every "
            "rank, or leave it unset.")


def agree_settings(exchange, items, device, check=None) -> list:
    """Every rank's values of the settings ``items`` (``[(name, value)]``), in one exchange:
    returns the rows, one list per rank. Raises on every rank, naming every setting whose
    values differ and each rank's value, for the settings ``check`` lists by index (all of
    them when ``check`` is None). ``check`` may be a callable of the rows: every rank
    computes it from the same rows, so every rank raises or none does."""
    rows = _rows(exchange, [int(v) for _, v in items], device)
    idx = range(len(items)) if check is None else (check(rows) if callable(check) else check)
    bad = [i for i in idx if any(r[i] != rows[0][i] for r in rows)]
    if bad:
        what = "; ".join(f"{items[i][0]} ("
                         + ", ".join(f"rank {p}: {r[i]}" for p, r in enumerate(rows)) + ")"
                         for i in bad)
        raise RuntimeError(
            f"EP load agreement: the ranks disagree on {what}. Every rank stops here, before "
            "any forward: launch every rank with the same arguments and environment.")
    return rows


class LoadSequenceBroken(RuntimeError):
    """This rank left a sequence of load-time collectives part-way: it raised after its
    peers entered the sequence, so the ranks no longer call the same collectives in the
    same order. The start must stop: a caller that logs a load failure and goes on
    (`tnd.model_runner.capture_model_owned_graphs`) re-raises this one."""


def agree_all_ok(exchange, ok: bool, device) -> bool:
    """True when ``ok`` is true on every rank."""
    return all(r[0] for r in _rows(exchange, [1 if ok else 0], device))


def agree_walk_continue(exchange, flat: bool, device) -> bool:
    """True when the context walk goes on: some rank's peak still rose
    (``flat`` false). The walk stops only when it stopped on every rank."""
    return not all(r[0] for r in _rows(exchange, [1 if flat else 0], device))


def agree_min(exchange, value: int, device) -> int:
    """The smallest ``value`` over the ranks."""
    return min(r[0] for r in _rows(exchange, [value], device))


#: The largest decode bucket `agree_buckets` can carry: the CSR builder's row limit
#: (`tnd.serve._MAX_SUPPORTED_ROWS`, 1,024), the ceiling of every bucket ladder.
_BUCKET_UNIVERSE = 1024


def agree_buckets(exchange, buckets, device) -> list:
    """The decode graph buckets EVERY rank holds: the convoy rounds ``T_group`` from rank 0's
    list, and each rank must hold the bucket it rounds to (`tnd.cuda_graph.convoy_bucket_export`).
    One presence mask over 1..1,024 per rank; a bucket above that is dropped."""
    mask = [0] * _BUCKET_UNIVERSE
    for b in buckets:
        if 1 <= int(b) <= _BUCKET_UNIVERSE:
            mask[int(b) - 1] = 1
    rows = _rows(exchange, mask, device)
    return [i + 1 for i in range(_BUCKET_UNIVERSE) if all(r[i] for r in rows)]


def agree_barrier(exchange, tag: int, device) -> None:
    """Return on every rank only once every rank has called it: the byte
    all-to-all waits for the peers, and the read-back waits for the all-to-all.

    ``tag`` names the point in the load sequence. Every rank sends its tag; a
    rank that meets a different tag raises on every rank, because the ranks are
    at different points and the next collective would pair the wrong calls."""
    got = [r[0] for r in _rows(exchange, [int(tag)], device)]
    if any(v != got[0] for v in got):
        per_rank = ", ".join(f"rank {p}: {v}" for p, v in enumerate(got))
        raise RuntimeError(
            f"EP load barrier: the ranks arrived at different points ({per_rank}). "
            "Every rank must reach the same load-time barriers in the same order.")


def agree_lanes_compact(exchange, compact: list, device) -> list:
    """``compact[i]``: whether this rank's checks let lane ``i`` be stored
    compactly (the lane order is the cache spec's, the same on every rank).
    Returns, per lane, whether it is compact on every rank. Raises when the
    ranks hold different lane counts (different cache specs)."""
    n = len(compact)
    counts = [r[0] for r in _rows(exchange, [n], device)]
    if any(c != n for c in counts):
        raise RuntimeError(
            "EP load agreement: the ranks hold different KV cache specs "
            f"(candidate lanes per rank: {counts}); every rank must load the same model "
            "with the same TND_KV_STORAGE settings")
    if n == 0:
        return []
    rows = _rows(exchange, [1 if c else 0 for c in compact], device)
    return [all(r[i] for r in rows) for i in range(n)]


def agree_lane_decisions(exchange, spec, decisions, device) -> tuple:
    """``(spec, decisions)`` of `tnd.kv_spec.decide_lane_storage` made the same
    on every rank: a lane stays compact only when it is compact on every rank;
    otherwise it is native, with the reason naming the group. Lanes of one kind
    stay together, because each rank already kept them together."""
    from dataclasses import replace
    from tnd.kv_spec import NATIVE
    keep = agree_lanes_compact(exchange, [d.format != NATIVE for d in decisions], device)
    out = []
    for d, ok in zip(decisions, keep):
        if d.format == NATIVE or ok:
            out.append(d)
            continue
        why = "(EP) another rank of the group keeps this lane native; the ranks decide alike"
        spec = spec.with_lane(d.lane, format=NATIVE, reason=why)
        out.append(replace(d, format=NATIVE, why=why,
                           bytes_per_entry=int(spec.lane(d.lane).bytes_per_entry)))
    return spec, out


def merge_seeds(per_rank) -> list:
    """``[(start, rows)]`` sorted by start: every rank's seeds, the smallest
    row count per start. ``per_rank``: one ``[(start, rows)]`` list per rank."""
    best: dict = {}
    for seeds in per_rank:
        for start, rows in seeds:
            s, r = int(start), int(rows)
            best[s] = r if s not in best else min(best[s], r)
    return sorted(best.items())


def agree_depth_cap_seeds(exchange, seeds, on: bool, device) -> list:
    """Every rank's depth-cap seeds merged (`merge_seeds`): the same list on
    every rank. ``seeds``: this rank's ``[(start, rows)]`` (empty when it has
    none). ``on``: this rank's TND_OOM_DEPTH_CAP; the ranks agree on it first
    and every rank raises when they differ, before any seed is exchanged."""
    seeds = [(int(s), int(r)) for s, r in seeds]
    head = _rows(exchange, [1 if on else 0, len(seeds)], device)
    ons = [h[0] for h in head]
    if any(o != ons[0] for o in ons):
        per_rank = ", ".join(f"rank {p}: {'on' if o else 'off'}" for p, o in enumerate(ons))
        raise RuntimeError(
            f"EP load agreement: the ranks disagree on TND_OOM_DEPTH_CAP ({per_rank}). "
            "The depth caps are agreed between the ranks at load, so set "
            "TND_OOM_DEPTH_CAP the same on every rank, or leave it unset.")
    width = max(h[1] for h in head)
    if not ons[0] or width == 0:
        return []
    flat = []
    for s, r in seeds:
        flat += [s, r]
    flat += [-1, -1] * (width - len(seeds))
    rows = _rows(exchange, flat, device)
    per_rank = [[(row[2 * i], row[2 * i + 1]) for i in range(width) if row[2 * i] >= 0]
                for row in rows]
    return merge_seeds(per_rank)


def node_key() -> tuple:
    """Two int32 that name this node: a hash of the kernel's boot id and the
    host name. Processes in one container on one node share both."""
    boot = ""
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot = f.read().strip()
    except OSError:
        pass
    h = hashlib.blake2b(f"{boot}|{socket.gethostname()}".encode(), digest_size=8).digest()
    lo = int.from_bytes(h[:4], "little", signed=True)
    hi = int.from_bytes(h[4:], "little", signed=True)
    return lo, hi


def ranks_on_this_node(exchange, device, key=None) -> int:
    """How many ranks of the group run on this node (at least 1)."""
    key = tuple(node_key() if key is None else key)
    rows = _rows(exchange, list(key), device)
    return max(1, sum(1 for r in rows if tuple(r) == key))


def env_on(name: str, env=None, default: str = "1") -> bool:
    """A 0/1 switch as `tnd.serve` reads it: anything starting with "0" is off."""
    env = os.environ if env is None else env
    return not (env.get(name) or default).strip().startswith("0")
