"""DeepSeek-V4 settings that both the runner and ``tnd.serve`` read.

No torch here: ``tnd.serve`` decides the auto prefill budget before any model
code is imported, and its CPU tests import it without a GPU.

One variable, one default, read in one place. Before this module the runner
read an unset ``TND_V4_CHUNK_GRAPHS`` as on, and ``tnd.serve`` read it as off.
So with the variable unset, ``--max-prefill-tokens auto`` never asked the runner
for the 8,192/4,096/2,048-row chunk graphs.
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

CHUNK_GRAPHS_ENV = "TND_V4_CHUNK_GRAPHS"


def chunk_graphs_on(env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether the V4 runner captures chunk 2+ graphs (`_ChunkGraphs`,
    the V4 chunk graphs).

    DEFAULT ON since 2026-10-13: +5-10 % single-request prefill on a B300 (12k
    9,324 -> 10,245 tok/s), and part of the configuration that measured 99-101 %
    of vLLM at c16/c32 on the SWE-bench contract. ``TND_V4_CHUNK_GRAPHS=0`` runs
    every chunk 2+ eagerly on the prefill road.

    ``env`` defaults to ``os.environ``. Read per call, so a test can set it."""
    env = os.environ if env is None else env
    return env.get(CHUNK_GRAPHS_ENV, "1") == "1"


GRAPH_MAX_ROWS_ENV = "TND_V4_GRAPH_MAX_ROWS"
# The largest prompt step a one-GPU V4 server captures a CUDA graph for, in rows
# (V4 cold-TTFT work, change 2). A graph pays while the eager forward is
# host-bound: its ~2,900 launches take longer than its kernels. Measured on 1x B200,
# V4-Flash, one chunk at 32k / 131k / 196k tokens of context, graph against eager
# (`prefill_paged`) wall (V4 gap census on 1x B200, 2026-11-22):
#   2,048 rows:  69.6 /  79.7 /  85.9 ms against 113.8 / 120.9 / 114.4 ms  (-25 to -39 %)
#   4,096 rows: 110.8 / 132.2 / 147.1 ms against 114.6 / 134.2 / 148.5 ms  (-1 to -3 %)
#   8,192 rows: 197.3 / 243.8 / 266.9 ms against 199.6 / 241.5 / 268.3 ms (within 1 %)
#   16,384 rows: 377.5 / 460.7 / 512.4 ms against 377.0 / 460.8 / 515.1 ms (within 1 %)
# Above 2,048 rows a graph saves at most 3 % and its memory pool is held for the
# server's life: the chunk-graph pool of sizes up to 4,096 rows was 2.8 GiB on that
# B200, KV the pool never gets.
GRAPH_MAX_ROWS_DEFAULT = 2048


def graph_max_rows(env: Optional[Mapping[str, str]] = None) -> int:
    """The largest prompt-step size (rows) a one-GPU V4 server captures a graph for:
    `GRAPH_MAX_ROWS_DEFAULT`, or ``TND_V4_GRAPH_MAX_ROWS`` when set (``0`` = no cap,
    the behaviour before 2026-11-22: graphs up to the prefill budget).

    It caps the sizes the runner derives itself: the chunk-graph sizes when
    ``TND_V4_CHUNK_GRAPH_ROWS`` is unset (`deepseek_v4_runner.chunk_graph_rows`) and the
    prompt length of the ``(B, S)`` prefill graphs (`prefill_graph_budget`). An
    explicit ``TND_V4_CHUNK_GRAPH_ROWS`` list is captured as given. ``tnd.serve``
    prices the startup reserve with it (`v4_startup_reserve_gib`). Read per call."""
    env = os.environ if env is None else env
    raw = str(env.get(GRAPH_MAX_ROWS_ENV, "") or "").strip()
    if not raw:
        return GRAPH_MAX_ROWS_DEFAULT
    try:
        return max(0, int(raw))
    except ValueError:
        return GRAPH_MAX_ROWS_DEFAULT


def graph_max_rows_set(env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether the operator named the cap: ``TND_V4_GRAPH_MAX_ROWS`` set and non-empty.
    Under expert or tensor parallelism the cap applies only then
    (`deepseek_v4_runner.graph_cap_on`): the 2026-11-22 census measured one GPU, and
    the switch is the A/B arm a multi-GPU run measures it with. Read per call."""
    env = os.environ if env is None else env
    return bool(str(env.get(GRAPH_MAX_ROWS_ENV, "") or "").strip())


def graph_rows_for(budget: int, env: Optional[Mapping[str, str]] = None) -> int:
    """The prompt rows the graph families size themselves to at a per-step prefill
    ``budget``: the budget, capped by `graph_max_rows` (no cap at 0)."""
    cap = graph_max_rows(env)
    budget = int(budget)
    return budget if cap <= 0 else min(budget, cap)
