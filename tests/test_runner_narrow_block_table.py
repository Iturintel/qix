"""A pure-decode step uploads only the block-table columns it reads (`tnd.model_runner`,
§5).

CPU only: `narrow_bt_cols` (how many columns), `narrow_bt_on` (which models), and
`GenerationModelRunner._h2d_block_table` on a CPU device (the persistent full-width table:
the read columns current, the rest left as earlier steps wrote them, the width unchanged).

    python -m pytest tests/test_runner_narrow_block_table.py -q
"""
from __future__ import annotations

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tnd import model_runner as mr  # noqa: E402


class ColsTest(unittest.TestCase):
    def test_q_nc_rows_read_32_of_7158_columns(self):
        # 3,584-token rows at block 128: 28 blocks + the one the next token may open, rounded to 32
        self.assertEqual(mr.narrow_bt_cols(3584, 128, 7158), 32)
        # j4: 204,800 tokens = 1,600 blocks + 1, rounded up to 1,632
        self.assertEqual(mr.narrow_bt_cols(204800, 128, 7158), 1632)

    def test_boundaries_keep_every_column(self):
        self.assertEqual(mr.narrow_bt_cols(0, 128, 7158), 7158)          # no bound known
        self.assertEqual(mr.narrow_bt_cols(7158 * 128, 128, 7158), 7158)  # the last block
        self.assertEqual(mr.narrow_bt_cols(100, 0, 64), 64)               # no block size

    def test_only_models_that_say_so(self):
        self.assertFalse(mr.narrow_bt_on(types.SimpleNamespace(), {}))
        yes = types.SimpleNamespace(narrow_block_table_ok=True)
        self.assertTrue(mr.narrow_bt_on(yes, {}))
        self.assertFalse(mr.narrow_bt_on(yes, {"TND_RUNNER_NARROW_BT": "0"}))

    def test_the_decode_graph_copies_the_same_columns_the_eager_upload_does(self):
        """`graph_block_table_cols` is what `CUDAGraphRunner.run` hands `populate`: the columns
        up to the longest row's last block for a model that narrows, None for every other case."""
        yes = types.SimpleNamespace(narrow_block_table_ok=True)
        lens = np.array([3584, 100, 3000], dtype=np.int32)
        self.assertEqual(mr.graph_block_table_cols(yes, lens, 128, 7158, {}), 32)
        self.assertEqual(mr.graph_block_table_cols(yes, lens, 128, 7158, {}),
                         mr.narrow_bt_cols(3584, 128, 7158))
        # A model that does not say so, the off switch, no rows, and a full-width table: all columns.
        self.assertIsNone(mr.graph_block_table_cols(types.SimpleNamespace(), lens, 128, 7158, {}))
        self.assertIsNone(mr.graph_block_table_cols(yes, lens, 128, 7158, {"TND_RUNNER_NARROW_BT": "0"}))
        self.assertIsNone(mr.graph_block_table_cols(yes, np.zeros(0, dtype=np.int32), 128, 7158, {}))
        self.assertIsNone(mr.graph_block_table_cols(yes, np.array([7158 * 128]), 128, 7158, {}))

    def test_the_llama_family_narrows_its_block_table(self):
        """gpt-oss and Qwen3-MoE inherit the flag from `TndLlamaForCausalLM`; a plain module does not."""
        from tnd.models.gpt_oss import TndGptOssForCausalLM
        from tnd.models.llama import TndLlamaForCausalLM
        from tnd.models.qwen3_moe import TndQwen3MoeForCausalLM

        for cls in (TndLlamaForCausalLM, TndQwen3MoeForCausalLM, TndGptOssForCausalLM):
            self.assertTrue(mr.narrow_bt_on(cls.__new__(cls), {}), cls.__name__)
        self.assertFalse(mr.narrow_bt_on(torch.nn.Module(), {}))


def _runner():
    r = types.SimpleNamespace(device="cpu", _kvb=types.SimpleNamespace(block_size=4),
                              _bt_full=None, max_num_seqs=8)
    for name in ("_h2d_long", "_h2d_block_table", "_bt_table", "_narrow_bt_need", "_h2d_packed"):
        setattr(r, name, getattr(mr.GenerationModelRunner, name).__get__(r))
    return r


class UploadTest(unittest.TestCase):
    def test_read_columns_current_tail_stale_width_kept(self):
        r = _runner()
        host = np.arange(3 * 100, dtype=np.int32).reshape(3, 100)
        a = r._h2d_block_table(host, max_seq_len=40)        # 10 blocks + 1 -> 32 columns
        self.assertEqual(tuple(a.shape), (3, 100))
        self.assertEqual(a.dtype, torch.long)
        self.assertTrue(torch.equal(a[:, :32], torch.from_numpy(host[:, :32]).long()))
        self.assertTrue(bool((a[:, 32:] == 0).all()))       # never written: block 0
        # the next step: new ids in the read columns; the tail keeps the first step's
        host2 = host + 1000
        b = r._h2d_block_table(host2, max_seq_len=40)
        self.assertTrue(torch.equal(b[:, :32], torch.from_numpy(host2[:, :32]).long()))
        self.assertTrue(bool((b[:, 32:] == 0).all()))

    def test_every_column_read_is_the_plain_upload(self):
        r = _runner()
        host = np.arange(2 * 8, dtype=np.int32).reshape(2, 8)
        a = r._h2d_block_table(host, max_seq_len=400)
        self.assertTrue(torch.equal(a, torch.from_numpy(host).long()))
        self.assertIsNone(r._bt_full)                       # no persistent table made

    def test_each_stream_keeps_its_own_table(self):
        # 2026-11-23: one table, kept by the first stream that wrote it, made every served
        # step upload the full width once a load-time step had run on a side stream
        r = _runner()
        r._bt_full = {12345: torch.full((8, 100), 7, dtype=torch.long)}  # another stream's
        host = np.arange(2 * 100, dtype=np.int32).reshape(2, 100)
        a = r._h2d_block_table(host, max_seq_len=8)         # 2 blocks + 1 -> 32 columns
        self.assertTrue(torch.equal(a[:, :32], torch.from_numpy(host[:, :32]).long()))
        self.assertTrue(bool((a[:, 32:] == 0).all()))       # its own table, not the 7s
        self.assertTrue(bool((r._bt_full[12345] == 7).all()))   # the other one untouched
        self.assertEqual(len(r._bt_full), 2)

    def test_packed_inputs_carry_the_narrow_table(self):
        # TND_RUNNER_PACKED_INPUTS=1: the one pinned copy holds the read columns only, and the
        # step gets the stream's full-width table, as on the unpacked path
        r = _runner()
        host = np.arange(3 * 100, dtype=np.int32).reshape(3, 100)
        batch = {"token_ids": np.array([5, 6, 7]), "positions": np.array([39, 20, 3]),
                 "slot_mapping": np.array([1, 2, 3]), "block_table": host,
                 "seq_lens": np.array([40, 21, 4]), "query_start_loc": np.array([0, 1, 2, 3]),
                 "sample_indices": np.array([0, 1, 2])}
        out = r._h2d_packed(batch, 3, 3, narrow_seq_len=40)
        bt = out[3]
        self.assertEqual(tuple(bt.shape), (3, 100))
        self.assertTrue(torch.equal(bt[:, :32], torch.from_numpy(host[:, :32]).long()))
        self.assertTrue(bool((bt[:, 32:] == 0).all()))
        self.assertTrue(torch.equal(out[1], torch.tensor([39, 20, 3])))
        full = r._h2d_packed(batch, 3, 3)                   # no bound: the whole table rides
        self.assertTrue(torch.equal(full[3], torch.from_numpy(host).long()))


if __name__ == "__main__":
    unittest.main()
