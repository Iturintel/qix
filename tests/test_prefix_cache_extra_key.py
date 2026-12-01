"""Integration test for the prefix-cache `extra_key` (cross-tenant isolation).

Drives the compiled `tnd._paged_core.EngineCore` directly (no model) with a fake
forward, exercising the full chain that unit tests on BlockHasher cannot:

    EngineCore.add_request(extra_key_lo/hi)  ->  SchedulerCore.add_request
      ->  BlockHasher(extra_key)             ->  chained block hashes
      ->  BlockManager.find_longest_cache_hit ->  scheduler prefix fast-forward

Observable signal: on a prefix-cache hit the scheduler fast-forwards the already
-cached computed tokens, so the first scheduling step prefills far fewer tokens
(batch["num_tokens"]). A request whose tokens match a cached prefix but carries a
DIFFERENT extra_key (a different tenant / LoRA / cache_salt) MUST miss and prefill
the whole prompt — otherwise it would read another tenant's KV blocks.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

build_dir = os.path.join(os.path.dirname(__file__), "..", "build")
python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)

BLOCK = 16
PROMPT_LEN = 64  # exactly 4 full blocks
_PROMPT = np.arange(PROMPT_LEN, dtype=np.int32)


def _import_engine_core():
    try:
        from tnd._paged_core import EngineCore
        return EngineCore
    except ImportError:
        return None


class _Driver:
    """Runs one request at a time to completion on a shared engine so the
    prefix cache built by an earlier request persists for later ones."""

    def __init__(self, engine):
        self.engine = engine
        self.started = False
        self.prev = None

    def _step(self):
        if not self.started:
            self.started = True
            return self.engine.step_initial()
        p = self.prev
        return self.engine.step(p["req_ids"], p["tokens"], p["finished"])

    def run(self, rid, klo=0, khi=0):
        """Add a request, return the number of tokens scheduled on its first
        prefill step, then drain it so its full blocks register in the cache."""
        self.engine.add_request(rid, _PROMPT, 4, extra_key_lo=klo, extra_key_hi=khi)
        batch = self._step()
        first_tokens = int(batch["num_tokens"])
        guard = 0
        while int(batch["num_reqs"]) > 0 and guard < 64:
            n = int(batch["num_reqs"])
            out = {
                "req_ids": np.asarray(batch["req_ids"][:n]).astype(np.uint64),
                "tokens": np.full(n, 42, dtype=np.int32),
                "finished": np.ones(n, dtype=bool),
            }
            self.prev = out
            batch = self.engine.step(out["req_ids"], out["tokens"], out["finished"])
            guard += 1
        return first_tokens


class TestPrefixCacheExtraKey(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        EngineCore = _import_engine_core()
        if EngineCore is None:
            raise unittest.SkipTest("_paged_core module not built")
        cls.EngineCore = EngineCore

    def _make_engine(self):
        return self.EngineCore(
            num_blocks=512, block_size=BLOCK, max_num_seqs=8,
            max_num_tokens=4096, max_blocks_per_seq=64, enable_caching=True,
        )

    def test_extra_key_isolates_identical_token_prefixes(self):
        d = _Driver(self._make_engine())

        cold = d.run(1, klo=0, khi=0)
        warm_same = d.run(2, klo=0, khi=0)
        warm_diff = d.run(3, klo=0xDEADBEEF, khi=0xCAFE)

        # Cold request has no cache to draw on -> prefills the whole prompt.
        self.assertEqual(cold, PROMPT_LEN)
        # Same tokens + same key -> prefix hit -> computed tokens fast-forwarded.
        self.assertLess(warm_same, cold,
                        "same-key warm request did not benefit from the cache")
        # Same tokens, DIFFERENT key -> must miss (cross-tenant isolation).
        self.assertEqual(warm_diff, PROMPT_LEN,
                         "different extra_key reused cached blocks — "
                         "cross-tenant KV cache leak")
        self.assertGreater(warm_diff, warm_same)


if __name__ == "__main__":
    unittest.main(verbosity=2)
