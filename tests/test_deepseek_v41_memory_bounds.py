"""DeepSeek-V4.1: two temporaries that did not fit the KV sizer's activation headroom.

Part of the V4.1 first-run memory work.

1. The indexer's score. ``V41Indexer.scores`` built a ``[B, S, H, T]`` bf16 tensor (and its
   ReLU and weighted copies). A ratio-1 layer scores every token of the context before the
   candidate mask, so at a 2,048-token chunk and 60k tokens of context that is 7.9 GB per
   layer, three times over. Now the queries run in slices under ``TND_V41_INDEX_SCORE_MB``:
   - no op output is larger than a third of the budget;
   - the scores equal the unsliced scores, and so do the selected entries;
   - 0 never slices; a non-number is refused.
2. The indexer's decode batch. A decode row has one query, so query slices cannot bound a
   batch: ``V41PagedRunner._index_scores`` gathers and scores in slices of rows instead, and a
   two-row decode gives the same logits sliced (one row at a time) as unsliced.
3. The window read. ``dequant_window`` made an fp32 copy of every row it read. Now it
   multiplies in bf16:
   - no fp32 tensor is created;
   - the result equals the fp32 formula bit for bit, for every E4M3 code and every scale
     byte the store can hold.

    PYTHONPATH=python python3.11 -m pytest tests/test_deepseek_v41_memory_bounds.py -v
"""
from __future__ import annotations

import os
import sys
import unittest

_TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS)
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
except ImportError:  # pragma: no cover
    torch = None
    TorchDispatchMode = object


class _Outputs(TorchDispatchMode):
    """Records every op's output tensors: dtype and storage bytes."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor):
                self.seen.append((str(func), t.dtype, t.untyped_storage().nbytes()))
        return out


@unittest.skipIf(torch is None, "torch not installed")
class IndexerScoreSlices(unittest.TestCase):
    # 8 heads x 512 entries: one query's three temporaries are 3 x 8 x 512 x 2 = 24,576 B, so
    # 64 queries (1.5 MiB) pass a 1 MiB budget and run as slices of 42 and 22.
    B, S, T, H = 1, 64, 512, 8

    def setUp(self):
        from tnd.models.deepseek_v41_layers import V41Indexer
        g = torch.Generator().manual_seed(11)
        torch.manual_seed(11)
        self.ix = V41Indexer(64, 32, 64, self.H, 32, 16, owns_keys=False, eps=1e-20).to(torch.bfloat16)
        self.x = torch.randn(self.B, self.S, 64, generator=g).to(torch.bfloat16)
        self.qr = torch.randn(self.B, self.S, 32, generator=g).to(torch.bfloat16)
        ang = torch.rand(self.S, 8, generator=g) * 6.28
        self.freqs = torch.polar(torch.ones_like(ang), ang)
        self.k = torch.randn(self.B, self.T, 32, generator=g).to(torch.bfloat16)

    def _scores(self, mb):
        with mock.patch.dict(os.environ, {"TND_V41_INDEX_SCORE_MB": str(mb)}), torch.inference_mode():
            rec = _Outputs()
            with rec:
                s = self.ix.scores(self.x, self.qr, self.freqs, self.k)
        return s, rec.seen

    def test_no_temporary_passes_a_third_of_the_budget(self):
        _, seen = self._scores(1)
        biggest = max(n for _, _, n in seen)
        self.assertLessEqual(biggest, 2 ** 20 // 3, f"largest op output {biggest} B")

    def test_slices_give_the_unsliced_scores_and_selection(self):
        from tnd.models.deepseek_v41_layers import V41Indexer
        whole, seen_whole = self._scores(0)
        sliced, _ = self._scores(1)
        self.assertGreater(max(n for _, _, n in seen_whole), 2 ** 20 // 3)   # 0 really is unsliced
        self.assertEqual(sliced.shape, (self.B, self.S, self.T))
        self.assertTrue(torch.equal(sliced, whole))
        self.assertTrue(torch.equal(V41Indexer.select(sliced, self.T, 64, self.T, 0),
                                    V41Indexer.select(whole, self.T, 64, self.T, 0)))

    def test_a_large_budget_runs_one_slice(self):
        calls = []
        orig = type(self.ix)._score_slice

        def spy(q, w, k):
            calls.append(q.shape[1])
            return orig(q, w, k)

        with mock.patch.object(type(self.ix), "_score_slice", staticmethod(spy)):
            self._scores(512)
            self.assertEqual(calls, [self.S])
            calls.clear()
            self._scores(1)
            self.assertEqual(calls, [42, 22])

    def test_the_budget_must_be_a_number(self):
        with mock.patch.dict(os.environ, {"TND_V41_INDEX_SCORE_MB": "lots"}):
            with self.assertRaisesRegex(ValueError, "TND_V41_INDEX_SCORE_MB"):
                self.ix.scores(self.x, self.qr, self.freqs, self.k)


@unittest.skipIf(torch is None, "torch not installed")
class DecodeBatchRowSlices(unittest.TestCase):
    BS = 16

    def _slots(self, bt_row, positions):
        return torch.tensor([int(bt_row[p // self.BS]) * self.BS + p % self.BS for p in positions])

    def _decode(self, sliced: bool):
        """Two 23-token prompts, then 6 batched decode steps; logits of every decode step."""
        from test_deepseek_v41_model import _pair
        import tnd.models.deepseek_v41_paged as paged
        _, args, _, eager = _pair()
        r = paged.V41PagedRunner(eager, num_blocks=32, block_size=self.BS)
        g = torch.Generator().manual_seed(5)
        a = torch.randint(0, args.vocab_size, (23,), generator=g)
        b = torch.randint(0, args.vocab_size, (23,), generator=g)
        bt = torch.tensor([[6, 7, 8], [12, 3, 14]], dtype=torch.int32)
        gathered_rows = []          # rows per index-score call
        from tnd.models.deepseek_v41_layers import V41Indexer
        orig = V41Indexer.score

        def spy(self_, q, w, index_k):
            gathered_rows.append(q.shape[0])
            return orig(self_, q, w, index_k)

        patches = [mock.patch.object(V41Indexer, "score", spy)]
        if sliced:   # a budget of one byte: every slice is one row
            patches.append(mock.patch.object(paged, "_index_score_budget_bytes", lambda: 1))
        out = []
        with patches[0], (patches[1] if sliced else mock.patch.dict(os.environ, {})), torch.inference_mode():
            lg = r(torch.cat([a, b]), torch.cat([torch.arange(23)] * 2),
                   slot_mapping=torch.cat([self._slots(bt[0], range(23)), self._slots(bt[1], range(23))]),
                   block_table=bt, query_start_loc=torch.tensor([0, 23, 46]))
            cur = torch.stack([lg[22].argmax(), lg[45].argmax()])
            gathered_rows.clear()
            for k in range(6):
                p = 23 + k
                lg = r(cur, torch.tensor([p, p]),
                       slot_mapping=torch.cat([self._slots(bt[0], [p]), self._slots(bt[1], [p])]),
                       block_table=bt, query_start_loc=torch.arange(3))
                out.append(lg.clone())
                cur = lg.argmax(-1)
        return out, gathered_rows

    def test_row_slices_give_the_unsliced_logits(self):
        whole, rows_whole = self._decode(sliced=False)
        sliced, rows_sliced = self._decode(sliced=True)
        self.assertTrue(rows_whole and set(rows_whole) == {2}, rows_whole)   # unsliced: both rows at once
        self.assertTrue(rows_sliced and set(rows_sliced) == {1}, rows_sliced)
        for k, (x, y) in enumerate(zip(whole, sliced)):
            self.assertTrue(torch.equal(x, y), f"decode step {k}")


@unittest.skipIf(torch is None, "torch not installed")
class WindowDequantInBf16(unittest.TestCase):
    def _codes_and_scales(self):
        codes = torch.arange(256, dtype=torch.uint8)
        codes = codes[(codes & 0x7F) != 0x7F]                    # drop the two NaN codes
        vals = codes.view(torch.float8_e4m3fn)
        scales = torch.arange(1, 255, dtype=torch.uint8)         # every byte the store can hold
        # Every value against every scale: 254 scales x 254 codes, padded to groups of 32.
        v = vals.repeat(len(scales), 1)
        pad = (-v.shape[1]) % 32
        v = torch.cat([v, torch.zeros(len(scales), pad, dtype=torch.uint8).view(torch.float8_e4m3fn)], 1)
        s = scales.view(-1, 1).repeat(1, v.shape[1] // 32)
        return v, s

    def test_bit_for_bit_equal_to_the_fp32_formula(self):
        from tnd.models.deepseek_v41_window import dequant_window, scale_of
        v, s = self._codes_and_scales()
        want = (v.float().reshape(v.shape[0], -1, 32) * scale_of(s).unsqueeze(-1)) \
            .reshape(v.shape).to(torch.bfloat16)
        got = dequant_window(v, s)
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(got.view(torch.int16), want.view(torch.int16)))

    def test_no_fp32_copy(self):
        from tnd.models.deepseek_v41_window import dequant_window
        v, s = self._codes_and_scales()
        rec = _Outputs()
        with rec:
            dequant_window(v, s)
        fp32 = [f for f, dt, _ in rec.seen if dt == torch.float32]
        self.assertEqual(fp32, [], f"fp32 outputs: {fp32}")

    def test_scale_bytes_are_exact_powers_of_two(self):
        from tnd.models.deepseek_v41_window import scale_of_bf16
        b = torch.arange(1, 255, dtype=torch.uint8)
        want = torch.exp2(b.double() - 127)
        self.assertTrue(torch.equal(scale_of_bf16(b).double(), want))


if __name__ == "__main__":
    unittest.main()
