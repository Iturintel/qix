"""The mixed-step route chooser on a chunk-sized step stream: no negative price, no extrapolated
prompt cost, no route flipped by a fit artefact (CPU).

#1017 (F5c) found the chooser's online least-squares fit of ``ms = a + b * P/1000 + c * D``
pricing a negative cost per prompt token on Qwen3 run 20261122230113 (1x H200): P was the
chunk size on most mixed steps, so the intercept and the slope traded off (down to -212.69 ms
per 1,000 tokens). The chooser no longer fits a line. It prices both routes at load per
(context, prompt, decode rows) grid point on live KV (`tnd.mixed_route.RoutePrice`), bilinear
between grid points and clamped at the grid's edges, and corrects a cell online by a factor
bounded to x[1/MAX_FACTOR, MAX_FACTOR] only when both routes were served there
. These tests replay #1017's synthetic stream (P on
the chunk for 85 % of steps, short follow-up prompts at deep contexts, a per-row context cost
the old model had no term for) against that design and pin #1017's two contracts: no negative
cost, no extrapolated prompt term.

Run: ``python -m pytest tests/test_model_runner_mixed_route_fit.py -q``
"""
from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from tnd.mixed_route import MixedRouteChooser, RoutePrice, ROUTES  # noqa: E402

CHUNK = 1024
P_GRID = [256, 1024, 2048, 4096]
D_GRID = [2, 8, 32, 128]
CTXS = (4096, 16384, 65536)
SPLIT_SHARE = 0.9   # the split route costs 90 % of the whole one, in the table and when served


def _uniform(seed: int):
    """Deterministic floats in [0, 1) (an LCG, independent of the numpy version)."""
    state = seed
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        yield (state >> 11) / float(1 << 53)


def true_ms(p: int, d: int, ctx: float, depth_ms_per_row: float = 0.06) -> float:
    """#1017's stream model: ``50 + 6*P/1000 + 0.30*D`` plus a per-row cost of deep context."""
    return 50 + 6 * p / 1000 + 0.30 * d + depth_ms_per_row * ctx / 1000 * d


def chunk_stream(n: int = 400, seed: int = 3):
    """``(P, D, ctx, ms)`` of the whole route: #1017's synthetic stream with its context kept."""
    u = _uniform(seed)
    out = []
    for _ in range(n):
        if next(u) < 0.85:
            p, ctx = CHUNK, 2000 + 4000 * next(u)
        else:
            p, ctx = int(32 + 968 * next(u)), 8000 + 22000 * next(u)
        d = int(20 + 108 * next(u))
        noise = 8.0 * (math.exp(0.25 * (next(u) + next(u) + next(u) - 1.5) * 2) - 1)
        out.append((p, d, ctx, true_ms(p, d, ctx) + noise))
    return out


def load_time_table() -> RoutePrice:
    """What `price_mixed_routes` measures at load: each grid point's step time, per route."""
    buckets = {}
    for c in CTXS:
        whole = [[true_ms(p, d, c) for d in D_GRID] for p in P_GRID]
        buckets[c] = {"P": list(P_GRID), "D": list(D_GRID),
                      "ms": {"whole": whole,
                             "split": [[SPLIT_SHARE * x for x in row] for row in whole]},
                      "enq_ms": {r: [[1.0] * len(D_GRID) for _ in P_GRID] for r in ROUTES},
                      "d_used": [list(D_GRID) for _ in P_GRID]}
    return RoutePrice(buckets)


def plain_least_squares(samples):
    """The online fit #1017 replaced: unconstrained least squares of ms on [1, P/1000, D]."""
    x = np.array([[1.0, p / 1000.0, d] for p, d, _, _ in samples])
    y = np.array([ms for _, _, _, ms in samples])
    return np.linalg.lstsq(x, y, rcond=None)[0]


def serve(ch: MixedRouteChooser, samples) -> None:
    for p, d, ctx, ms in samples:
        ch.observe("whole", p, d, int(ctx), ms)
        ch.observe("split", p, d, int(ctx), SPLIT_SHARE * ms)


class ChunkStreamTest(unittest.TestCase):

    def test_chunk_sized_stream_gives_no_negative_price_and_no_extrapolation(self):
        samples = chunk_stream()
        # the defect #1017 fixed: a line fitted to this stream costs a prompt token negatively
        self.assertLess(plain_least_squares(samples)[1], -50.0)
        t = load_time_table()
        ch = MixedRouteChooser(t)
        serve(ch, samples)
        # every correction stays inside its bound, so no served stream can drive a price to 0
        lo, hi = 1.0 / ch.MAX_FACTOR, ch.MAX_FACTOR
        for cell in ch.cells.values():
            self.assertTrue(lo - 1e-12 <= cell["k"] <= hi + 1e-12, cell["k"])
        for route in ROUTES:
            for ctx in (1000, 8000, 30000, 200000):
                for p in (1, 256, CHUNK, 4096, 100000):
                    for d in (1, 20, 64, 128, 500):
                        self.assertGreater(t.price(route, p, d, ctx), 0.0, (route, p, d, ctx))
                # no extrapolation: beyond the grid a step prices at the grid's edge
                self.assertEqual(t.price(route, 100000, 64, ctx), t.price(route, P_GRID[-1], 64, ctx))
                self.assertEqual(t.price(route, 1, 1, ctx), t.price(route, P_GRID[0], D_GRID[0], ctx))

    def test_a_fit_artefact_cannot_flip_the_measured_cheaper_route(self):
        # the table says split is 10 % cheaper at every shape (beyond the 3 % margin); the served
        # stream agrees, with the noise and the unmodelled context cost of #1017's stream
        ch = MixedRouteChooser(load_time_table())
        serve(ch, chunk_stream(seed=11))
        for p, d, ctx in ((CHUNK, 64, 3000), (300, 100, 20000), (4096, 8, 60000)):
            self.assertEqual(ch.choose(p, d, ctx, True), "split", (p, d, ctx))
        self.assertEqual(ch.flipped, 0)
        self.assertEqual(ch.decided, {"whole": 0, "split": 3})


if __name__ == "__main__":
    unittest.main()
