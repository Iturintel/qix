"""DeepSeek-V4.1 on TND's paged cache (``tnd.models.deepseek_v41_paged.V41PagedRunner``)
against TND's eager V4.1 model, which equals DeepSeek's reference
(``tests/test_deepseek_v41_model.py``).

The runner keeps every byte of history in block arenas addressed by the server's
block table. Blocks are scattered and out of order here, as a real allocator
hands them out.

What is pinned:
1. One sequence: a prefill plus 10 decode steps equal the eager model bit for bit.
2. A prompt in two chunks (25 + 15 tokens, so a ratio-2 group is split across the
   two calls) equals one prefill, and so do the decode steps after it.
3. A prefix-cache hit: a second sequence points its block table at the first
   one's two full blocks and computes only its last 8 tokens. Its logits equal a
   full prefill of its own 40 tokens.
4. Two copies of one sequence, in different blocks, decoded as one batch, stay
   bit-identical to each other: no row reads another row's arena.
5. Three sequences of different lengths, decoded as one batch, produce the same
   tokens as each sequence alone. Logits match within GEMM rounding on the first
   step. Later steps are not bit-equal: a GEMM over more rows rounds
   differently, the stored KV inherits that, and a near-tied bf16 top-k pick can
   flip. That is batch variance, not addressing (point 4 rules that out).

    python3 -m pytest tests/test_deepseek_v41_paged.py -v
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

BS = 16


def _slots(bt_row, positions):
    return torch.tensor([int(bt_row[p // BS]) * BS + p % BS for p in positions])


@unittest.skipIf(torch is None, "torch not installed")
class PagedRunner(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, self.args, _, self.eager = _pair()
        self.make = lambda: V41PagedRunner(self.eager, num_blocks=32, block_size=BS)
        self.g = torch.Generator().manual_seed(7)

    def _eager(self, ids, n_dec, tokens=None):
        """Eager logits for a prefill of ``ids`` then ``n_dec`` greedy steps
        (or the given ``tokens``)."""
        self.eager.reset_caches()
        with torch.inference_mode():
            out = [self.eager(ids.unsqueeze(0), 0)[0]]
            for k in range(n_dec):
                t = (out[-1].argmax(-1, keepdim=True) if tokens is None
                     else torch.tensor([tokens[k]]))
                out.append(self.eager(t.unsqueeze(0), ids.numel() + k)[0])
        return out

    def _run(self, r, toks, start, bt):
        """One sequence, tokens ``toks`` at positions ``start ..``, one call."""
        n = toks.numel()
        return r(toks, torch.arange(start, start + n), slot_mapping=_slots(bt[0], range(start, start + n)),
                 block_table=bt, query_start_loc=torch.tensor([0, n]))

    def test_one_sequence_equals_the_eager_model(self):
        x = torch.randint(0, self.args.vocab_size, (40,), generator=self.g)
        bt = torch.tensor([[5, 9, 2, 7, 11, 13, 1, 3]], dtype=torch.int32)
        want = self._eager(x, 10)
        r = self.make()
        with torch.inference_mode():
            got = [self._run(r, x, 0, bt)[-1]]
            for k in range(10):
                got.append(self._run(r, got[-1].argmax().view(1), 40 + k, bt)[0])
        for k, (a, b) in enumerate(zip(got, want)):
            self.assertTrue(torch.equal(a, b), f"step {k}")

    def test_a_chunked_prompt_equals_one_prefill(self):
        x = torch.randint(0, self.args.vocab_size, (40,), generator=self.g)
        bt = torch.tensor([[3, 5, 7, 9]], dtype=torch.int32)
        want = self._eager(x, 3)
        r = self.make()
        with torch.inference_mode():
            self._run(r, x[:25], 0, bt)                    # ends inside a ratio-2 group
            got = [self._run(r, x[25:], 25, bt)[-1]]
            for k in range(3):
                got.append(self._run(r, got[-1].argmax().view(1), 40 + k, bt)[0])
        for k, (a, b) in enumerate(zip(got, want)):
            self.assertTrue(torch.equal(a, b), f"step {k}")

    def test_a_prefix_cache_hit_reads_the_cached_blocks(self):
        a = torch.randint(0, self.args.vocab_size, (40,), generator=self.g)
        b = torch.cat([a[:32], torch.randint(0, self.args.vocab_size, (8,), generator=self.g)])
        bt_a = torch.tensor([[5, 9, 2]], dtype=torch.int32)
        bt_b = torch.tensor([[5, 9, 20]], dtype=torch.int32)    # blocks 5, 9 shared
        r = self.make()
        with torch.inference_mode():
            self._run(r, a, 0, bt_a)
            got = self._run(r, b[32:], 32, bt_b)[-1]
        self.assertTrue(torch.equal(got, self._eager(b, 0)[0]))

    def test_twin_rows_in_different_blocks_stay_identical(self):
        x = torch.randint(0, self.args.vocab_size, (23,), generator=self.g)
        bt = torch.tensor([[6, 7, 8], [12, 3, 14]], dtype=torch.int32)
        r = self.make()
        with torch.inference_mode():
            lg = r(torch.cat([x, x]), torch.cat([torch.arange(23)] * 2),
                   slot_mapping=torch.cat([_slots(bt[0], range(23)), _slots(bt[1], range(23))]),
                   block_table=bt, query_start_loc=torch.tensor([0, 23, 46]))
            self.assertTrue(torch.equal(lg[22], lg[45]))
            cur = torch.stack([lg[22].argmax(), lg[45].argmax()])
            for k in range(10):
                p = 23 + k
                lg = r(cur, torch.tensor([p, p]),
                       slot_mapping=torch.cat([_slots(bt[0], [p]), _slots(bt[1], [p])]),
                       block_table=bt, query_start_loc=torch.arange(3))
                self.assertTrue(torch.equal(lg[0], lg[1]), f"decode step {k}")
                cur = lg.argmax(-1)

    def test_a_batch_decodes_the_tokens_each_sequence_decodes_alone(self):
        lens = [40, 23, 9]                                  # two end inside a ratio-2 group
        seqs = [torch.randint(0, self.args.vocab_size, (n,), generator=self.g) for n in lens]
        bt = torch.tensor([[1, 2, 3, 4], [6, 7, 8, 0], [10, 11, 0, 0]], dtype=torch.int32)
        r = self.make()
        steps = 8
        with torch.inference_mode():
            qsl = [0, 40, 63, 72]
            lg = r(torch.cat(seqs), torch.cat([torch.arange(n) for n in lens]),
                   slot_mapping=torch.cat([_slots(bt[b], range(n)) for b, n in enumerate(lens)]),
                   block_table=bt, query_start_loc=torch.tensor(qsl))
            got = [[lg[qsl[b + 1] - 1]] for b in range(3)]
            for k in range(steps):
                cur = torch.stack([got[b][-1].argmax() for b in range(3)])
                p = [lens[b] + k for b in range(3)]
                lg = r(cur, torch.tensor(p),
                       slot_mapping=torch.cat([_slots(bt[b], [p[b]]) for b in range(3)]),
                       block_table=bt, query_start_loc=torch.arange(4))
                for b in range(3):
                    got[b].append(lg[b])
        for b in range(3):
            want = self._eager(seqs[b], steps)
            self.assertTrue(torch.equal(got[b][0], want[0]), f"seq {b} prefill")
            torch.testing.assert_close(got[b][1], want[1], rtol=0, atol=1e-5)
            self.assertEqual([int(t.argmax()) for t in got[b]],
                             [int(t.argmax()) for t in want], f"seq {b} tokens")

    def test_a_block_size_that_splits_a_group_is_refused(self):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        with self.assertRaisesRegex(ValueError, "straddle"):
            V41PagedRunner(self.eager, num_blocks=4, block_size=15)


if __name__ == "__main__":
    unittest.main()
