"""The graph planner under expert parallelism (the planner's "phase 5": rank 0 plans,
every rank replays that plan).

Under expert parallelism (EP) every rank is a process with its own requests and
its own `GraphPlanner`. Two rules keep the ranks in step:

* Every rank captures the same recordings at load, in the same order. A capture
  runs eager warm-ups, and each warm-up enters the MoE all-to-all, so a rank that
  captures a size its peers skip waits in the all-to-all forever.
* While serving, every rank replays the same row counts in the same order. Rank
  0's coordinator sends its planner's answer on the convoy (wire v5,
  csrc/distributed/convoy_coordinator.h) and each rank maps it to its own
  recordings (`GraphPlanner::convoy_plan`). Nothing records while serving.

`PlannerGroup` is the load-time half: a small all-gather of integers over the EP
dispatcher's byte all-to-all, so rank 0 can take a decision and every rank reads
the same one (`graph_family.capture_at_load` uses it for the room, the worth
rule and each size to record). It runs at load only; nothing here is on the
step path.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class PlannerGroup:
    """The EP group seen by the graph planner at load.

    ``gather(values) -> [values of rank 0, values of rank 1, ...]``: every rank
    calls it with a list of the same length, in the same order (a collective).
    Production builds it on the dispatcher's byte all-to-all (`for_runner`);
    tests pass an in-process fake."""

    def __init__(self, rank: int, world: int, gather):
        self.rank = int(rank)
        self.world = int(world)
        self._gather = gather

    @property
    def lead(self) -> bool:
        """Rank 0 takes every load-time decision; the others follow it."""
        return self.rank == 0

    def gather(self, values) -> list:
        """Every rank's ``values`` (ints), in rank order."""
        values = [int(v) for v in values]
        if self.world <= 1:
            return [values]
        rows = self._gather(values)
        return [[int(v) for v in row] for row in rows]

    def from_lead(self, values) -> list:
        """Rank 0's ``values``, on every rank."""
        return self.gather(values)[0]

    def minimum(self, value: int) -> int:
        """The smallest ``value`` of any rank (the room every rank has)."""
        return min(row[0] for row in self.gather([value]))


def _dispatcher_gather(dispatcher, world: int, device):
    """`PlannerGroup.gather` over the dispatcher's byte all-to-all: every rank
    sends its values to every rank (`tnd._ep_runner._dispatcher_exchange`)."""
    from tnd._ep_runner import _dispatcher_exchange
    exchange = _dispatcher_exchange(dispatcher, world)

    def gather(values):
        import torch
        rows = exchange(torch.tensor(values, dtype=torch.int64, device=device))
        return rows.tolist()
    return gather


def for_runner(runner):
    """The `PlannerGroup` of ``runner``'s EP group, or None when the runner has
    no EP dispatcher or its group has one rank. One rank has no peer to stay in
    step with, so it keeps the ordinary single-GPU planner, adaptation included:
    a GPU started with ``TND_EP_WORLD_SIZE=1`` must not lose it (that setting
    once cost 22-33 % unnoticed, CLAUDE.md "Direction")."""
    dispatcher = getattr(runner, "_ep_dispatcher", None)
    if dispatcher is None:
        return None
    world = int(dispatcher.world_size())
    if world <= 1:
        return None
    rank = int(dispatcher.rank())
    device = getattr(runner, "device", None)
    if device is None or str(device) == "cuda":
        import torch
        device = torch.device("cuda", torch.cuda.current_device())
    return PlannerGroup(rank, world, _dispatcher_gather(dispatcher, world, device))
