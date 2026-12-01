"""A prefilling convoy's pad rows run no per-token op on DeepSeek-V4.1's one-forward
road ( row C). Each EP rank embeds only its real
tokens (a rank with no prompt embeds none), while every rank still makes the same MoE
dispatches and Engram exchanges, which `Lockstep._check` verifies.

Built on the lockstep rig of ``tests/test_ep_v41_lockstep.py``; the rig's own tests
are not re-collected here.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))

from test_ep_v41_lockstep import W, Lockstep  # noqa: E402


class ConvoyPads(Lockstep):
    def setUp(self):
        super().setUp()
        # per rank, one count list per tree built for it; the rig builds a reference
        # tree before the ranks' trees, so the test reads each rank's LAST tree
        self._embedded = {r: [] for r in range(W)}

    def _tree(self, shard):
        """The rig's tree, with every embed call's token count recorded."""
        tree = super()._tree(shard)
        counts: list = []
        self._embedded[shard[0]].append(counts)
        real = tree.embed.forward

        def fwd(ids):
            counts.append(int(ids.numel()))
            return real(ids)
        tree.embed.forward = fwd
        return tree

    @property
    def embedded(self):
        return {r: self._embedded[r][-1] for r in range(W)}

    def test_one_forward_leaves_the_convoy_pads_out(self):
        with mock.patch.dict(os.environ, {"TND_V41_ONE_FORWARD": "1"}):
            calls, runners, want, got = self._scenario(one_forward=True)
        self.assertEqual([self.embedded[r][0] for r in range(W)], [12, 14, 0])
        # the decode-only step keeps its 1-token pads, as the schedule does
        self.assertEqual([self.embedded[r][1] for r in range(W)], [2, 2, 2])
        self._check(calls, runners, want, got)


# The rig's own tests run from their own file; do not collect them twice.
for _name in [n for n in dir(Lockstep) if n.startswith("test_")]:
    setattr(ConvoyPads, _name, None)


if __name__ == "__main__":
    unittest.main()
