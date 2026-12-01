"""sink/window_left wiring in decode_attention / decode_attention_cuda / prefill_attention
(plan G3a's Python half). CPU only, no CUDA, no FlashInfer.

Only one kernel (csrc/attention/flashinfer_decode.cu) carries a sink or a window. Every
other path here (v1/v2, cascade, the SDPA/Python fallback, FlashAttention varlen prefill)
has neither. These tests pin the refusal contract: a caller that asks for a sink gets a
loud error when that one kernel's preconditions are not met, never a quietly wrong answer
with the sink dropped.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.attention import decode_attention, prefill_attention  # noqa: E402


class _CpuKVCache:
    """The minimal surface decode_attention reads before ever reaching a
    kernel: num_kv_heads, block_size, and (for the CPU/SDPA fallback only)
    read_decode. No real paged cache behind it."""

    num_kv_heads = 4
    block_size = 16
    dtype = torch.float16

    def read_decode(self, layer_idx, block_table, seq_lens, max_seq_len):
        n = block_table.shape[0]
        max_len = int(seq_lens.max().item())
        k = torch.randn(n, max_len, self.num_kv_heads, 64)
        v = torch.randn(n, max_len, self.num_kv_heads, 64)
        return k, v


class SinkRefusalOnCpuTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.query = torch.randn(2, 4, 64)  # CPU tensor: query.is_cuda is False
        self.kv_cache = _CpuKVCache()
        self.block_table = torch.zeros(2, 1, dtype=torch.int32)
        self.seq_lens = torch.tensor([3, 5], dtype=torch.int32)

    def test_decode_attention_with_a_sink_on_cpu_raises_not_implemented(self):
        sink = torch.zeros(4)
        with self.assertRaises(NotImplementedError):
            decode_attention(self.query, self.kv_cache, 0, self.block_table,
                             self.seq_lens, num_queries_per_kv=1, sink=sink)

    def test_decode_attention_with_only_window_left_on_cpu_also_raises(self):
        with self.assertRaises(NotImplementedError):
            decode_attention(self.query, self.kv_cache, 0, self.block_table,
                             self.seq_lens, num_queries_per_kv=1, window_left=127)

    def test_decode_attention_with_no_sink_takes_the_ordinary_cpu_path(self):
        # Regression guard: the new checks must not fire for every existing
        # caller (sink=None, window_left=-1, the defaults).
        out = decode_attention(self.query, self.kv_cache, 0, self.block_table,
                               self.seq_lens, num_queries_per_kv=1)
        self.assertEqual(out.shape, self.query.shape)

    def test_prefill_attention_with_a_sink_raises_not_implemented(self):
        q = torch.randn(8, 4, 64)
        with self.assertRaises(NotImplementedError):
            prefill_attention(q, q, q, torch.tensor([0, 8]), num_prefills=1,
                             num_queries_per_kv=1, sink=torch.zeros(4))

    def test_prefill_attention_with_no_sink_is_unaffected(self):
        q = torch.randn(8, 4, 64)
        out = prefill_attention(q, q, q, torch.tensor([0, 8]), num_prefills=1,
                                num_queries_per_kv=1)
        self.assertEqual(out.shape, q.shape)


if __name__ == "__main__":
    unittest.main()
