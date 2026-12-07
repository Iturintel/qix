"""The KV pool is sized from memory measured at startup, not from reserves.

Before 2026-10-18 DeepSeek-V4 held back 25 GiB for one prefill step (priced as
16,384 rows; the measured peak was 2.94-3.02 GiB at 8,192) and 8 + 8 GiB for its
graph pools (measured 3.38-3.90 and 0.33-0.65 GiB). `GenerationModelRunner.
_measure_memory` now runs dummy prefill steps and the graph captures on a probe
pool, releases them, and sizes the pool from what they took
. These tests pin the arithmetic on a fake GPU.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tnd import memory_probe as mp  # noqa: E402
from tnd.config import compute_auto_num_gpu_blocks  # noqa: E402
from tnd.model_runner import GenerationModelRunner  # noqa: E402
from tnd.model_runner_base import BaseModelRunner  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20


class ServeStepsTest(unittest.TestCase):
    """`memory_probe.serve_steps`: the serving steps the KV-growth reserve is measured on
    ."""

    def test_the_serving_steps_read_only_what_an_earlier_step_wrote(self):
        # gpt-oss-120b on 1x H100: 512-row chunks, 162 rows, 16-token blocks, 8,192 tokens;
        # the probe's walk reached a chunk from position 1024
        steps = mp.serve_steps(512, 162, 16, 8192, 201088, 8192, 5592, depth=1024)
        self.assertEqual([lbl for lbl, _ in steps],
                         ["prompt of 512 tokens",
                          "prompt chunk of 512 tokens from position 0",
                          "prompt chunk of 512 tokens from position 512",
                          "prompt chunk of 512 tokens from position 1024",
                          "decode at position 1536",
                          "162 one-token prompts", "decode at 162 rows",
                          "161 decode rows beside a prompt of 512 tokens"])
        written = set()
        for _, b in steps:
            n, nd, qsl = b["num_reqs"], b["num_decodes"], b["query_start_loc"]
            self.assertEqual(b["num_tokens"], int(qsl[-1]))
            self.assertLessEqual(b["num_tokens"], 8192)
            for i in range(n):
                start = int(b["positions"][qsl[i]])
                bt = b["block_table"][i]
                read = {int(bt[p // 16]) * 16 + p % 16 for p in range(start)}
                self.assertLessEqual(read, written, "a row reads a slot nothing wrote")
                self.assertEqual(i < nd, int(qsl[i + 1] - qsl[i]) == 1 and start > 0)
            written |= set(int(s) for s in b["slot_mapping"])
        self.assertLess(max(written) // 16, 5592)
        self.assertEqual(mp.serve_steps(512, 162, 16, 8192, 201088, 8192, 40)[3][0],
                         "7 decode rows beside a prompt of 512 tokens",
                         "a pool with room for 8 more blocks: 8 rows")
        self.assertEqual(len(mp.serve_steps(512, 162, 16, 8192, 201088, 512, 40)), 3,
                         "no token room beside the chunk: no mixed step")
        self.assertEqual(len(mp.serve_steps(512, 162, 16, 8192, 201088, 8192, 32, depth=1024)),
                         1, "no block beside the chunk: the prompt step only, no walk")
        self.assertEqual(mp.serve_steps(512, 0, 16, 8192, 201088, 8192, 32 + 100, depth=4096)[-1][0],
                         "decode at position 1536", "the walk is cut to the spare blocks")

    def test_under_mtp_every_decode_row_is_a_pair(self):
        """`serve_steps(pairs=True)`: the same steps, each decode row an MTP pair as the
        assembler's pad mode builds it (two positions, both written, spec keys, no
        spec_slots), still reading only what an earlier step wrote; 2 tokens per decode row
        against the step's token cap."""
        steps = mp.serve_steps(512, 162, 16, 8192, 201088, 8192, 5592, depth=1024, pairs=True)
        self.assertEqual([lbl for lbl, _ in steps][4:],
                         ["decode at position 1536 (an MTP pair)", "162 one-token prompts",
                          "decode at 162 rows (MTP pairs)",
                          "161 decode rows (MTP pairs) beside a prompt of 512 tokens"])
        written = set()
        for _, b in steps:
            n, nd, qsl = b["num_reqs"], b["num_decodes"], b["query_start_loc"]
            for i in range(n):
                start = int(b["positions"][qsl[i]])
                bt = b["block_table"][i]
                self.assertLessEqual({int(bt[p // 16]) * 16 + p % 16 for p in range(start)},
                                     written, "a row reads a slot nothing wrote")
                if i < nd:
                    self.assertEqual(b["positions"][qsl[i]:qsl[i + 1]].tolist(),
                                     [start, start + 1])
                    self.assertEqual((int(b["seq_lens"][i]), int(b["sample_indices"][i])),
                                     (start + 2, int(qsl[i]) + 1))
            if nd:
                self.assertEqual((b["num_spec_rows"], b["num_decode_tokens"]), (nd, 2 * nd))
                self.assertEqual(b["spec_k"].tolist(), [1] * nd + [0] * (n - nd))
            self.assertNotIn("spec_slots", b)
            written |= set(int(s) for s in b["slot_mapping"])
        self.assertLess(max(written) // 16, 5592)
        # the token cap: 8,192 - 7,936 = 256 tokens beside the chunk hold 128 pairs
        self.assertEqual(mp.serve_steps(7936, 162, 16, 8192, 201088, 8192, 5592,
                                        pairs=True)[-1][0],
                         "128 decode rows (MTP pairs) beside a prompt of 7936 tokens")

    def test_without_pairs_the_rows_are_the_old_code_s(self):
        """MTP off: `_row_batch` gives its dict of b89f3b6b0 for every step `serve_steps`
        builds, byte for byte."""
        for _, b in mp.serve_steps(512, 162, 16, 8192, 201088, 8192, 5592, depth=1024):
            n, nd, qsl = b["num_reqs"], b["num_decodes"], b["query_start_loc"]
            # the block list: the table row without its zero tail (the table starts as zeros)
            rows = [(int(b["positions"][qsl[i]]), int(qsl[i + 1] - qsl[i]),
                     [int(x) for x in np.trim_zeros(b["block_table"][i], "b")])
                    for i in range(n)]
            old = _old_row_batch(rows, nd, 16, 8192, 201088)
            self.assertEqual(sorted(b), sorted(old))
            for k in b:
                if isinstance(b[k], np.ndarray):
                    self.assertEqual(b[k].dtype, old[k].dtype, k)
                    self.assertTrue(np.array_equal(b[k], old[k]), k)
                else:
                    self.assertEqual((type(b[k]), b[k]), (type(old[k]), old[k]), k)


def _old_row_batch(rows, decodes, block_size, max_blocks_per_seq, vocab_size):
    """`memory_probe._row_batch` at b89f3b6b0, verbatim but for its check."""
    n = len(rows)
    bt = np.zeros((n, max_blocks_per_seq), dtype=np.int32)
    pos, slots, lens, qsl = [], [], [], [0]
    for i, (start, tokens, blocks) in enumerate(rows):
        bt[i, :len(blocks)] = blocks
        p = np.arange(start, start + tokens, dtype=np.int32)
        pos.append(p)
        slots.append(bt[i, p // block_size] * block_size + p % block_size)
        lens.append(start + tokens)
        qsl.append(qsl[-1] + tokens)
    qsl = np.asarray(qsl, dtype=np.int32)
    T = int(qsl[-1])
    return {
        "token_ids": ((np.arange(T, dtype=np.int64) * 7919 + 13) % max(1, vocab_size)
                      ).astype(np.int32),
        "positions": np.concatenate(pos).astype(np.int32),
        "slot_mapping": np.concatenate(slots).astype(np.int32),
        "block_table": bt,
        "seq_lens": np.asarray(lens, dtype=np.int32),
        "query_start_loc": qsl,
        "sample_indices": (qsl[1:] - 1).astype(np.int32),
        "req_ids": np.arange(1, n + 1, dtype=np.uint64),
        "req_indices": np.arange(n, dtype=np.int32),
        "num_reqs": n, "num_tokens": T,
        "num_decodes": int(decodes), "num_prefills": n - int(decodes),
        "max_seq_len": int(max(lens)),
    }


if __name__ == "__main__":
    unittest.main()
