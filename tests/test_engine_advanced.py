import sys
import os
import unittest
import numpy as np

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)

try:
    from tnd import PagedAttentionEngine, EngineConfig, CacheConfig, SchedulerConfig
except ImportError:
    PagedAttentionEngine = None

class TestEngineAdvanced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if PagedAttentionEngine is None:
            raise unittest.SkipTest("tnd module not available or _paged_core not built")

    def test_mixed_batching_req_ids_reordering(self):
        engine = PagedAttentionEngine(EngineConfig(
            cache=CacheConfig(num_gpu_blocks=16, block_size=16),
            scheduler=SchedulerConfig(max_num_seqs=2, scheduling_policy="fcfs", max_prefill_tokens=3)
        ))

        # max_prefill_tokens is a PER-STEP prefill budget (not per-row): step 1
        # admits req 100's 3-token chunk and exhausts the budget, so req 200
        # is NOT admitted this step.
        engine.add_request(100, [1, 2, 3, 4], 10)
        engine.add_request(200, [5, 6], 10)

        b1 = engine.step()
        self.assertEqual([int(r) for r in b1["req_ids"]], [100])
        self.assertEqual(list(b1["seq_lens"]), [3])
        self.assertEqual(b1["num_decodes"], 0)
        self.assertEqual(b1["num_prefills"], 1)

        # Intermediate chunk: feed a (garbage) sampled token — the fold gate
        # must drop it (no output token appended).
        b2 = engine.step({
            "req_ids": np.array([100], dtype=np.uint64),
            "req_indices": np.array([b1["req_indices"][0]], dtype=np.int32),
            "tokens": np.array([777], dtype=np.int32),
            "finished": np.array([False], dtype=bool)
        })

        # Step 2: req 100's final prompt token (1 token => decode-classified,
        # not budget-gated) + req 200's whole 2-token prefill within budget.
        # Decode region first: [100, 200].
        self.assertEqual([int(r) for r in b2["req_ids"]], [100, 200])
        self.assertEqual(list(b2["seq_lens"]), [4, 2])
        self.assertEqual(b2["num_decodes"], 1)
        self.assertEqual(b2["num_prefills"], 1)

        # Feed real tokens for both completing rows; step 3 is pure decode.
        idx100 = int(np.where(b2["req_ids"] == 100)[0][0])
        idx200 = int(np.where(b2["req_ids"] == 200)[0][0])
        b3 = engine.step({
            "req_ids": np.array([100, 200], dtype=np.uint64),
            "req_indices": np.array([b2["req_indices"][idx100], b2["req_indices"][idx200]], dtype=np.int32),
            "tokens": np.array([50, 60], dtype=np.int32),
            "finished": np.array([False, False], dtype=bool)
        })
        self.assertEqual(b3["num_decodes"], 2)
        self.assertEqual(b3["num_prefills"], 0)
        self.assertEqual(sorted(int(r) for r in b3["req_ids"]), [100, 200])
        self.assertEqual(sorted(b3["seq_lens"]), [3, 5])

if __name__ == '__main__':
    unittest.main()
