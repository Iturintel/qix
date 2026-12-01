"""The prefill CUDA graph must not share the decode graph's memory pool, and
must not be replayed on the side stream concurrently with it.

Both are latent: the prefill graph's gate rejects every real row today, so
neither condition is reachable in production. They were reached on 2026-08-11 by
widening that gate, and each is fatal:

  * shared pool  -> graphs captured into one CUDA memory pool share their
    internal allocations; concurrent replay aliases them. Illegal memory access
    on the first mixed step.
  * concurrent replay -> engine stall. 156 mixed steps in 25 minutes, no error,
    the client hit its 1500 s timeout.

Found in the 2026-08-11 review of the chunked prefill graph.

These are source-level assertions: the conditions live in construction and
stream-selection code that needs a GPU to execute, so the guard is that the code
still says what it must say. Cheap, and it fails loudly if someone "optimises"
the pool back into being shared.
"""

from __future__ import annotations

import ast
import os
import unittest

_HERE = os.path.dirname(__file__)
_RUNNER = os.path.join(_HERE, "..", "python", "tnd", "model_runner.py")


class PrefillGraphIsolationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(_RUNNER) as fh:
            cls.src = fh.read()
        cls.tree = ast.parse(cls.src)

    def test_prefill_graph_does_not_share_the_decode_pool(self):
        """PrefillCUDAGraphRunner(...) must be built with graph_pool=None."""
        found = []
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = getattr(fn, "id", None) or getattr(fn, "attr", None)
            if name != "PrefillCUDAGraphRunner":
                continue
            for kw in node.keywords:
                if kw.arg == "graph_pool":
                    found.append(kw.value)
        self.assertTrue(found, "no PrefillCUDAGraphRunner(graph_pool=...) call found")
        for value in found:
            self.assertIsInstance(
                value, ast.Constant,
                "graph_pool must be the literal None, not an expression — "
                "sharing the decode graph's pool makes concurrent replay alias "
                "the two graphs' intermediates (illegal memory access).",
            )
            self.assertIsNone(
                value.value,
                "graph_pool must be None so the prefill graph owns its pool.",
            )

    def test_graph_replay_is_not_pinned_to_the_side_stream(self):
        """_enqueue_prefill must choose its stream, not hardwire the side one.

        The eager fallback belongs on the side stream (real overlap); a captured
        graph must not replay there concurrently with the decode graph.
        """
        self.assertIn(
            "TND_PREFILL_GRAPH_SIDE_STREAM", self.src,
            "the concurrent-replay opt-in knob is gone — check that graph "
            "replay is still serialised onto the main stream by default.",
        )
        self.assertNotIn(
            "def _enqueue_prefill():\n            with torch.cuda.stream(self._prefill_stream):",
            self.src,
            "_enqueue_prefill pins ALL prefill work to the side stream again; "
            "a captured graph replayed there concurrently with the decode graph "
            "stalls the engine (2026-08-11).",
        )


if __name__ == "__main__":
    unittest.main()
