"""The decode step's structural questions are answered once
row H2).

`graph_ctx_limit`, `_indexed_ratio` and `supports_cuda_graph` walk every layer through
nn.Module attribute lookups. A selecting decode step asked them 9 times
(`select_kmax_for` read the limit once per context bucket): ~0.4 ms of host time before the
graph launch on 1x B200, with the GPU idle. They are now kept per layer list. CPU only.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402


class _Indexer:
    reads = 0

    @property
    def index_topk(self):
        _Indexer.reads += 1
        return 512


def _stack(n_csa=21, n_hca=20, stacked=True):
    blocks = []
    for i in range(n_csa + n_hca + 2):
        ratio = 0 if i < 2 else (4 if i % 2 == 0 else 128)
        attn = types.SimpleNamespace(compress_ratio=ratio, indexer=_Indexer() if ratio == 4 else None)
        blocks.append(types.SimpleNamespace(attn=attn, ffn=types.SimpleNamespace(stacked=stacked)))
    return types.SimpleNamespace(blocks=blocks, mtp=None)


def _model(stack):
    m = object.__new__(V4ForCausalLM)
    m.__dict__["stack"] = stack
    return m


class StepStructureMemoTest(unittest.TestCase):
    def test_a_selecting_step_walks_the_layers_once(self):
        m = _model(_stack())
        _Indexer.reads = 0
        self.assertEqual(513 * 4 - 1, m.graph_ctx_limit)
        first = _Indexer.reads
        for _ in range(10):
            self.assertIsNotNone(m.select_kmax_for(204801))
            self.assertEqual(4, m._indexed_ratio())
        self.assertEqual(first, _Indexer.reads, "the layers were walked again")

    def test_a_new_layer_list_is_answered_anew(self):
        m = _model(_stack())
        self.assertEqual(2051, m.graph_ctx_limit)
        s2 = _stack()
        for b in s2.blocks:
            if b.attn.indexer is not None:
                b.attn.compress_ratio = 8
        m.__dict__["stack"] = s2
        self.assertEqual(513 * 8 - 1, m.graph_ctx_limit)
        self.assertEqual(8, m._indexed_ratio())

    def test_only_a_true_graph_answer_is_kept(self):
        st = _stack(stacked=False)
        m = _model(st)
        self.assertFalse(m.supports_cuda_graph)
        for b in st.blocks:                       # the experts get stacked at load
            b.ffn.stacked = True
        self.assertTrue(m.supports_cuda_graph)
        self.assertIsNone(m.select_kmax_for(100))  # under the limit: nothing to select


if __name__ == "__main__":
    unittest.main()
