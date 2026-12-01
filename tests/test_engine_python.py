"""Python integration tests for the paged attention engine."""

import sys
import os
import unittest

import numpy as np

# Resolve the `tnd` package that carries the compiled `_paged_core` .so. The
# build dir holds a COMPLETE `tnd/` package (POST_BUILD copies every .py next to
# the .so), so the build dir must win over the source `python/` tree — otherwise
# `tnd` resolves to a .so-less copy and the whole suite skips. The active build
# dir is TND_BUILD_DIR (e.g. build_t28), then build_t28, then build; inserted at
# index 0 so it precedes any source-tree fallback.
_here = os.path.dirname(__file__)
_build_dir = None
for _cand in (os.environ.get("TND_BUILD_DIR"), "build_t28", "build"):
    if not _cand:
        continue
    _p = _cand if os.path.isabs(_cand) else os.path.join(_here, '..', _cand)
    if os.path.isdir(_p) and os.path.isdir(os.path.join(_p, "tnd")):
        _build_dir = _p
        break
if _build_dir is not None:
    sys.path.insert(0, _build_dir)
else:
    # Source-tree fallback (in-tree build that drops the .so into python/tnd).
    sys.path.insert(0, os.path.join(_here, '..', 'python'))


class TestImport(unittest.TestCase):
    """Test that the C++ module can be imported."""

    def test_import_paged_core(self):
        try:
            from tnd._paged_core import EngineCore
            self.assertIsNotNone(EngineCore)
        except ImportError:
            self.skipTest("_paged_core module not built")


class TestEngineCore(unittest.TestCase):
    """Test the C++ EngineCore directly."""

    @classmethod
    def setUpClass(cls):
        try:
            from tnd._paged_core import EngineCore
            cls.EngineCore = EngineCore
        except ImportError:
            raise unittest.SkipTest("_paged_core module not built")

    def make_engine(self, num_blocks=256, block_size=16, max_num_seqs=32,
                    max_num_tokens=1024, max_blocks_per_seq=64):
        return self.EngineCore(
            num_blocks=num_blocks,
            block_size=block_size,
            max_num_seqs=max_num_seqs,
            max_num_tokens=max_num_tokens,
            max_blocks_per_seq=max_blocks_per_seq,
            enable_caching=True,
        )

    def test_construction(self):
        engine = self.make_engine()
        self.assertEqual(engine.num_running(), 0)
        self.assertEqual(engine.num_waiting(), 0)
        self.assertEqual(engine.num_free_blocks(), 256)

    def test_add_request(self):
        engine = self.make_engine()
        tokens = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        engine.add_request(1, tokens, 10)
        self.assertEqual(engine.num_waiting(), 1)

    def test_step_initial(self):
        engine = self.make_engine()
        tokens = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        engine.add_request(1, tokens, 10)

        result = engine.step_initial()
        self.assertEqual(result['num_reqs'], 1)
        self.assertEqual(result['num_tokens'], 5)
        self.assertEqual(result['num_prefills'], 1)
        self.assertEqual(result['num_decodes'], 0)

    def test_prefill_admission_cap(self):
        """TND_MAX_PREFILL_SEQS / set_max_prefill_seqs: at most N prompts in
        their prefill phase at once; the rest keep their place in the queue
        (the V4 long-prompt study, lever 1)."""
        engine = self.make_engine()
        self.assertEqual(engine.max_prefill_seqs(), 0)   # off by default
        engine.set_max_prefill_seqs(2)
        self.assertEqual(engine.max_prefill_seqs(), 2)
        tokens = np.arange(1, 9, dtype=np.int32)
        for rid in range(1, 5):
            engine.add_request(rid, tokens, 10)
        result = engine.step_initial()
        self.assertEqual(result['num_prefills'], 2)
        self.assertEqual(result['num_reqs'], 2)
        self.assertEqual(engine.num_waiting(), 2)
        # Off again: the two waiting prompts enter on the next step beside
        # the two that now decode.
        engine.set_max_prefill_seqs(0)
        new_tokens = np.array([42, 42], dtype=np.int32)
        finished = np.array([False, False], dtype=bool)
        result = engine.step(np.array([1, 2], dtype=np.uint64), new_tokens, finished)
        self.assertEqual(result['num_prefills'], 2)
        self.assertEqual(result['num_decodes'], 2)
        self.assertEqual(engine.num_waiting(), 0)

    def test_step_with_output(self):
        engine = self.make_engine()
        tokens = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        engine.add_request(1, tokens, 10)

        # First step (prefill)
        result = engine.step_initial()
        self.assertEqual(result['num_reqs'], 1)

        # Step with model output
        out_ids = np.array([1], dtype=np.uint64)
        out_tokens = np.array([42], dtype=np.int32)
        out_finished = np.array([False], dtype=bool)
        result2 = engine.step(out_ids, out_tokens, out_finished)
        self.assertGreaterEqual(result2['num_reqs'], 0)

    def test_abort(self):
        engine = self.make_engine()
        tokens = np.array([1, 2, 3], dtype=np.int32)
        engine.add_request(1, tokens, 10)
        engine.add_request(2, tokens, 10)

        engine.step_initial()  # Both start running
        engine.abort_request(1)
        self.assertEqual(engine.num_running(), 1)

    def test_drain_finished(self):
        engine = self.make_engine()
        tokens = np.array([1, 2, 3], dtype=np.int32)
        engine.add_request(1, tokens, 1)

        engine.step_initial()

        # Mark as finished
        out_ids = np.array([1], dtype=np.uint64)
        out_tokens = np.array([42], dtype=np.int32)
        out_finished = np.array([True], dtype=bool)
        result = engine.step(out_ids, out_tokens, out_finished)

        finished = result["finished_ids"]
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0], 1)

    def test_full_lifecycle(self):
        """Full lifecycle: add → prefill → decode → finish."""
        engine = self.make_engine()
        tokens = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        engine.add_request(1, tokens, max_output=3)

        # Step 1: Prefill
        batch = engine.step_initial()
        self.assertEqual(batch['num_reqs'], 1)
        self.assertEqual(batch['num_tokens'], 5)

        # Steps 2-4: Decode
        for i in range(3):
            out_ids = np.array([1], dtype=np.uint64)
            out_tokens = np.array([100 + i], dtype=np.int32)
            out_finished = np.array([i == 2], dtype=bool)  # Finish on step 3
            batch = engine.step(out_ids, out_tokens, out_finished)

        finished = batch["finished_ids"]
        self.assertEqual(len(finished), 1)
        self.assertEqual(engine.num_running(), 0)

    def test_batch_arrays(self):
        """Verify batch arrays have expected shapes."""
        engine = self.make_engine(max_blocks_per_seq=32)
        tokens = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        engine.add_request(1, tokens, 10)

        batch = engine.step_initial()

        # Check array shapes
        self.assertEqual(batch['block_table'].shape[0], 1)  # 1 request
        self.assertEqual(batch['block_table'].shape[1], 32)  # max_blocks_per_seq
        self.assertEqual(batch['slot_mapping'].shape[0], 5)  # 5 tokens
        self.assertEqual(batch['seq_lens'].shape[0], 1)
        self.assertEqual(batch['query_start_loc'].shape[0], 2)  # num_reqs + 1
        self.assertEqual(batch['token_ids'].shape[0], 5)


class TestPagedAttentionEngine(unittest.TestCase):
    """Test the Python engine wrapper."""

    @classmethod
    def setUpClass(cls):
        try:
            from tnd import PagedAttentionEngine
            cls.Engine = PagedAttentionEngine
        except ImportError:
            raise unittest.SkipTest("tnd module not available")
        try:
            from tnd._paged_core import EngineCore  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("_paged_core module not built")

    def test_import(self):
        from tnd import PagedAttentionEngine, EngineConfig
        self.assertIsNotNone(PagedAttentionEngine)
        self.assertIsNotNone(EngineConfig)

    def test_create_engine(self):
        from tnd.config import EngineConfig
        engine = self.Engine(EngineConfig())
        self.assertEqual(engine.num_running, 0)

    def test_add_and_step(self):
        from tnd.config import EngineConfig
        engine = self.Engine(EngineConfig())
        engine.add_request(1, [1, 2, 3, 4, 5], max_new_tokens=10)
        batch = engine.step()
        self.assertEqual(batch['num_reqs'], 1)
        self.assertEqual(batch['num_tokens'], 5)

    def test_add_request_task_kwarg_compat(self):
        """Bug #4 regression: /v1/completions adapters forward task=None.

        The TaskType plumbing from f0e29e2 was reverted; the Python wrapper
        keeps a keyword-only shim so callers do not get a TypeError.
        """
        from tnd.config import EngineConfig
        engine = self.Engine(EngineConfig())
        engine.add_request(1, [1, 2, 3, 4, 5], max_new_tokens=10, task=None)
        engine.add_request(2, [1, 2, 3, 4, 5], max_new_tokens=10, task="generate")
        self.assertEqual(engine.num_waiting + engine.num_running, 2)

    def test_add_request_task_embed_accepted(self):
        """task="embed" is a first-class task, not a rejected one.

        The C++ scheduler routes ``task="embed"`` through a single-step embed
        lifecycle (``TaskType::EMBED``; ``parse_task_and_coerce`` coerces
        ``max_new_tokens`` to 0 and emits one pooled vector after prefill).
        See CLAUDE.md "Embedding workloads" and ``csrc/core/engine_core.cpp``.
        add_request must therefore ADMIT the request (no NotImplementedError).

        (This test previously asserted rejection. It only ever passed because
        the old harness resolved ``tnd`` to the .so-less source tree, skipping
        the whole class; once the build dir wins, the stale assertion surfaced
        as a CI failure on the spec-decode merge.)
        """
        from tnd.config import EngineConfig
        engine = self.Engine(EngineConfig())
        engine.add_request(1, [1, 2, 3], max_new_tokens=0, task="embed")
        self.assertEqual(engine.num_waiting + engine.num_running, 1)


if __name__ == '__main__':
    unittest.main()
