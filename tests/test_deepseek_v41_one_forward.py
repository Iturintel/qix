"""DeepSeek-V4.1, one forward per step (``TND_V41_ONE_FORWARD=1``; serving plan Phase D).

The per-row path runs one 40-layer forward per multi-token row plus one for the 1-token
rows. The one-forward path runs ONE layer loop over every token of the step: Engram, the
mHC mixes, the norms and the MoE once over the packed tokens, and attention per
sequence inside the loop.

Pinned (CPU, the tiny model of ``test_deepseek_v41_model``):
1. Over prompts of two lengths, a mixed step (a new prompt beside two decode rows) and
   three decode steps, the one-forward path's logits equal the per-row path's bit for
   bit on CPU (the plan's Phase D gate). On a GPU, packing changes GEMM row counts,
   which can move the last bits; it changes no addressing.
2. The layer loop runs once per step: the MoE of each layer is called once, against
   ``1 + multi-token rows`` times on the per-row path.
3. Off by default.

    PYTHONPATH=python python3.11 -m pytest tests/test_deepseek_v41_one_forward.py -v
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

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
class OneForward(unittest.TestCase):
    def _steps(self, one_forward: bool):
        """Runs the same five steps; returns (per-step logits of each row's last token,
        per-step count of MoE calls)."""
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, args, _, eager = _pair()
        r = V41PagedRunner(eager, num_blocks=40, block_size=BS)
        V = args.vocab_size
        g = torch.Generator().manual_seed(21)
        a, b, c = (torch.randint(0, V, (n,), generator=g) for n in (23, 17, 9))
        bt = torch.tensor([[6, 7, 8, 9], [12, 3, 14, 15], [20, 21, 22, 23]], dtype=torch.int32)
        moe_calls = []
        n_calls = [0]
        ffn_types = {type(blk.ffn) for blk in eager.layers}
        origs = {t: t.forward for t in ffn_types}

        def counting(orig):
            def f(self_, *a_, **k_):
                n_calls[0] += 1
                return orig(self_, *a_, **k_)
            return f

        patches = [mock.patch.object(t, "forward", counting(origs[t])) for t in ffn_types]
        env = {"TND_V41_ONE_FORWARD": "1" if one_forward else "0"}
        out = []

        def call(toks, pos, slots, rows, qsl):
            n_calls[0] = 0
            lg = r(toks, pos, slot_mapping=slots, block_table=bt[rows], query_start_loc=qsl)
            moe_calls.append(n_calls[0])
            return lg

        with mock.patch.dict(os.environ, env), torch.inference_mode():
            for p in patches:
                p.start()
            try:
                # step 1: two prompts of different lengths (two multi-token rows)
                lg = call(torch.cat([a, b]), torch.cat([torch.arange(23), torch.arange(17)]),
                          torch.cat([_slots(bt[0], range(23)), _slots(bt[1], range(17))]),
                          [0, 1], torch.tensor([0, 23, 40]))
                out.append(torch.stack([lg[22], lg[39]]))
                na, nb = lg[22].argmax().view(1), lg[39].argmax().view(1)
                # step 2: a new prompt beside two decode rows
                lg = call(torch.cat([c, na, nb]),
                          torch.cat([torch.arange(9), torch.tensor([23, 17])]),
                          torch.cat([_slots(bt[2], range(9)), _slots(bt[0], [23]), _slots(bt[1], [17])]),
                          [2, 0, 1], torch.tensor([0, 9, 10, 11]))
                out.append(torch.stack([lg[8], lg[9], lg[10]]))
                cur = torch.stack([lg[8].argmax(), lg[9].argmax(), lg[10].argmax()])
                # steps 3-5: decode all three
                pos = torch.tensor([9, 24, 18])
                for _ in range(3):
                    lg = call(cur, pos, torch.cat([_slots(bt[2], [int(pos[0])]),
                                                   _slots(bt[0], [int(pos[1])]),
                                                   _slots(bt[1], [int(pos[2])])]),
                              [2, 0, 1], torch.arange(4))
                    out.append(lg.clone())
                    cur, pos = lg.argmax(-1), pos + 1
            finally:
                for p in patches:
                    p.stop()
        return out, moe_calls, len(eager.layers)

    def test_same_tokens_and_logits_as_the_per_row_path(self):
        rows, _, _ = self._steps(one_forward=False)
        one, _, _ = self._steps(one_forward=True)
        for k, (x, y) in enumerate(zip(rows, one)):
            self.assertTrue(torch.equal(x, y), f"step {k}: logits differ")

    def test_the_layer_loop_runs_once_per_step(self):
        _, per_row, L = self._steps(one_forward=False)
        _, one, _ = self._steps(one_forward=True)
        # per-row: step 1 two prompts; step 2 one prompt + the decode batch; steps 3-5 decodes
        self.assertEqual(per_row, [2 * L, 2 * L, L, L, L])
        self.assertEqual(one, [L] * 5)

    def test_off_by_default(self):
        from tnd.models.deepseek_v41_paged import _one_forward
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V41_ONE_FORWARD", None)
            self.assertFalse(_one_forward())


if __name__ == "__main__":
    unittest.main()
