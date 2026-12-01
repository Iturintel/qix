"""`tnd.batch_validation.validate_batch_indices` — the device-assert backstop.

An out-of-range gather index is unrecoverable once it reaches the GPU. Torch
asserts on the DEVICE:

    IndexKernelUtils.cu:16: vectorized_gather_kernel: block: [477,0,0],
    thread: [22,0,0] Assertion `ind >= 0 && ind < ind_dim_size` failed.

printed once per offending thread, naming no request, no row and no value — and
the CUDA context is poisoned, so every in-flight request dies with it. Runs
31900202711 and 31907445843 both ended exactly there (`completed=0/256`), with
the Python traceback pointing at whichever `.cpu()` happened to sync first
rather than at the kernel that failed.

The check runs on the host, before any kernel launches, over arrays that are
already materialised. Contracts pinned here:

  * an over-long sequence (position beyond the model's trained window) is named
    as such — that is the failure both runs actually hit;
  * a token id outside the embedding matrix is named with its value;
  * a block-table entry outside the KV pool is named with its value;
  * a valid batch passes untouched, and the check is skippable for A/B;
  * degenerate batches (num_tokens/num_reqs 0) are not treated as errors.

The validator is torch-free (numpy only) and lives in its own module precisely
so it can be tested here — no GPU, no weights, no torch import. `model_runner`
calls it at the top of `forward()` with the three bounds the runner knows.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))


from tnd.batch_validation import (  # noqa: E402
    BatchIndexError,
    validate_batch_indices,
)

BOUNDS = dict(vocab_size=1000, max_position=32768, num_gpu_blocks=2048)


def _batch(*, token_ids, positions, block_table, num_reqs=None):
    return {
        "num_tokens": len(token_ids),
        "num_reqs": num_reqs if num_reqs is not None else len(block_table),
        "token_ids": np.asarray(token_ids, dtype=np.int64),
        "positions": np.asarray(positions, dtype=np.int64),
        "block_table": np.asarray(block_table, dtype=np.int64),
    }


class IndexValidationTest(unittest.TestCase):
    def setUp(self):
        os.environ.pop("TND_SKIP_INDEX_VALIDATION", None)

    def validate(self, batch, **overrides):
        validate_batch_indices(batch, **{**BOUNDS, **overrides})

    def test_valid_batch_passes(self):
        batch = _batch(token_ids=[1, 2, 3, 4], positions=[0, 1, 2, 3],
                       block_table=[[0, 1]])
        self.validate(batch)  # must not raise

    def test_position_past_the_trained_window_is_named(self):
        """The failure runs 31900202711 / 31907445843 actually hit: a 35,249-token
        sequence against a 32,768-token window."""
        batch = _batch(token_ids=[1, 2], positions=[32767, 35248],
                       block_table=[[0]])
        with self.assertRaises(BatchIndexError) as cm:
            self.validate(batch)
        msg = str(cm.exception)
        self.assertIn("position=35248", msg)
        self.assertIn("[0, 32768)", msg)
        self.assertIn("trained context window", msg)

    def test_token_id_outside_the_embedding_matrix_is_named(self):
        batch = _batch(token_ids=[5, 4096], positions=[0, 1], block_table=[[0]])
        with self.assertRaises(BatchIndexError) as cm:
            self.validate(batch)
        self.assertIn("token_id=4096", str(cm.exception))
        self.assertIn("[0, 1000)", str(cm.exception))

    def test_negative_token_id_is_named(self):
        """A -1 sentinel that leaked into the token stream trips `ind >= 0`."""
        batch = _batch(token_ids=[5, -1], positions=[0, 1], block_table=[[0]])
        with self.assertRaises(BatchIndexError) as cm:
            self.validate(batch)
        self.assertIn("token_id=-1", str(cm.exception))

    def test_block_table_entry_outside_the_pool_is_named(self):
        batch = _batch(token_ids=[1], positions=[0], block_table=[[0, 9999]])
        with self.assertRaises(BatchIndexError) as cm:
            self.validate(batch)
        self.assertIn("block_table entry=9999", str(cm.exception))
        self.assertIn("[0, 2048)", str(cm.exception))

    def test_message_carries_the_batch_shape(self):
        """A wall of device asserts named nothing; this must name the batch."""
        batch = _batch(token_ids=[1, 2, 3], positions=[0, 1, 40000],
                       block_table=[[0], [1]])
        with self.assertRaises(BatchIndexError) as cm:
            self.validate(batch)
        self.assertIn("num_reqs=2", str(cm.exception))
        self.assertIn("num_tokens=3", str(cm.exception))

    def test_skip_env_disables_the_check(self):
        os.environ["TND_SKIP_INDEX_VALIDATION"] = "1"
        try:
            batch = _batch(token_ids=[99999], positions=[999999],
                           block_table=[[99999]])
            self.validate(batch)  # must not raise
        finally:
            os.environ.pop("TND_SKIP_INDEX_VALIDATION", None)

    def test_empty_batch_is_not_an_error(self):
        self.validate({"num_tokens": 0, "num_reqs": 0})

    def test_missing_position_limit_skips_only_that_check(self):
        """A config without max_position_embeddings must not fail every batch."""
        batch = _batch(token_ids=[1], positions=[10**6], block_table=[[0]])
        self.validate(batch, max_position=0)  # inert; other checks still ran


if __name__ == "__main__":
    unittest.main()
