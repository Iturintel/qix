"""DeepSeek-V4.1's FP8 window store (``tnd.models.deepseek_v41_window``).

Part of the V4.1 window planes, step C0.

What is pinned:
1. ``quant_window`` then ``dequant_window`` gives back exactly every row that
   ``V41Attention.window_kv`` can produce. Cases:
   - rows from ``fp8_round_trip(x, 32)`` over scales 2**-20 .. 2**20, in bf16 and fp32;
   - zero groups;
   - groups whose max is exactly 448 * 2**k;
   - E4M3 subnormals;
   - groups that were encoded with a larger scale than the smallest that fits.
2. ``scale_of(b)`` is exactly 2**(b - 127) for every scale byte.
3. The store:
   - a -1 slot writes to the trash slot;
   - ``read_planned`` zeroes invalid rows;
   - slots are computed as ``V4PagedWindow`` computes them.
4. The runner with this store equals the runner with a bf16 ``V4PagedWindow`` bit for
   bit over a prefill, a chunked prefill, decodes, a two-row decode batch and a prefix
   hit. ``tests/test_deepseek_v41_paged.py`` also checks it against the eager model.
5. Bytes: 40 layers x (512 + 16) = 21,120 per token slot on V4.1-Flash.

    python3 -m pytest tests/test_deepseek_v41_window.py -v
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


@unittest.skipIf(torch is None, "torch not installed")
class Codec(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(3)

    def _exact(self, v):
        from tnd.models.deepseek_v41_window import dequant_window, quant_window
        q, b = quant_window(v)
        self.assertEqual((q.dtype, b.dtype), (torch.float8_e4m3fn, torch.uint8))
        self.assertEqual(b.shape[-1], v.shape[-1] // 32)
        self.assertTrue(torch.equal(dequant_window(q, b).float(), v.float()))

    def test_window_kv_rows_round_trip_exactly(self):
        from tnd.kernels.v4_fp8_linear import fp8_round_trip
        mag = torch.exp2(torch.randint(-20, 21, (3000, 1), generator=self.g).float())
        x = torch.randn(3000, 512, generator=self.g) * mag
        for dt in (torch.bfloat16, torch.float32):
            self._exact(fp8_round_trip(x.to(dt), 32))

    def test_edge_groups(self):
        rows = torch.zeros(5, 64)
        rows[1, :32] = torch.linspace(-448, 448, 32).to(torch.float8_e4m3fn).float()   # max 448
        rows[2, :32] = rows[1, :32] * 2.0 ** 9                                           # 448 * 2**9
        rows[3, :32] = torch.tensor([2.0 ** -9 * k for k in range(1, 8)] * 4 + [1.0] * 4)  # subnormals
        # Max 96 * 2**-3 = 12: an encoder may have used scale 2**-1 (codes up to 24);
        # this one picks 2**-5 (codes x16, up to 384). Same numbers.
        rows[4, :32] = torch.tensor([96.0, 12.0, -0.75, 0.0] * 8) * 2.0 ** -3
        self._exact(rows.to(torch.bfloat16))

    def test_scale_bytes_are_exact(self):
        from tnd.models.deepseek_v41_window import scale_of
        b = torch.arange(1, 255, dtype=torch.uint8)
        want = torch.tensor([2.0 ** (int(k) - 127) for k in b])
        self.assertTrue(torch.equal(scale_of(b), want))

    def test_a_width_off_the_group_is_refused(self):
        from tnd.models.deepseek_v41_window import V41WindowStore, quant_window
        with self.assertRaises(ValueError):
            quant_window(torch.zeros(1, 48))
        with self.assertRaises(ValueError):
            V41WindowStore(1, 2, BS, 48)


@unittest.skipIf(torch is None, "torch not installed")
class Store(unittest.TestCase):
    def test_writes_reads_and_the_trash_slot(self):
        from tnd.kernels.v4_fp8_linear import fp8_round_trip
        from tnd.models.deepseek_v41_window import V41WindowStore
        from tnd.models.deepseek_v4_paged_window import V4PagedWindow
        s = V41WindowStore(2, 4, BS, 64)
        self.assertEqual(s.bytes_per_slot(40, 512), 21120)
        kv = fp8_round_trip(torch.randn(3, 64).to(torch.bfloat16), 32)
        s.write(1, torch.tensor([5, -1, 17]), kv)
        got = s.read_planned(1, torch.tensor([[5, 17, s.trash]]),
                             torch.tensor([[True, True, False]]))
        self.assertTrue(torch.equal(got[0, 0], kv[0]))
        self.assertTrue(torch.equal(got[0, 1], kv[2]))
        self.assertTrue(torch.equal(got[0, 2], torch.zeros(64, dtype=torch.bfloat16)))
        self.assertTrue(torch.equal(s.read_planned(1, torch.tensor([[s.trash]]),
                                                   torch.tensor([[True]]))[0, 0], kv[1]))
        self.assertTrue(torch.equal(s.read_planned(0, torch.tensor([[5]]), torch.tensor([[True]])),
                                    torch.zeros(1, 1, 64, dtype=torch.bfloat16)))
        bt = torch.tensor([[2, 0, 3]], dtype=torch.int32)
        pos = torch.tensor([[-1, 0, 17, 40]])
        ref = V4PagedWindow(1, 4, BS, 64, device="cpu", fp8=False)
        self.assertTrue(torch.equal(s.slots_for_positions_batched(bt, pos),
                                    ref.slots_for_positions_batched(bt, pos)))


@unittest.skipIf(torch is None, "torch not installed")
class RunnerAB(unittest.TestCase):
    """The same script through two runners: FP8 store vs a bf16 V4PagedWindow."""

    def setUp(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        from tnd.models.deepseek_v4_paged_window import V4PagedWindow
        _, self.args, _, eager = _pair()
        self.fp8 = V41PagedRunner(eager, num_blocks=32, block_size=BS)
        self.bf16 = V41PagedRunner(eager, num_blocks=32, block_size=BS)
        self.bf16.window = V4PagedWindow(len(eager.roles), 33, BS, eager.cfg.head_dim,
                                         device="cpu", dtype=torch.bfloat16, fp8=False)
        self.g = torch.Generator().manual_seed(11)

    def _call(self, r, rows):
        """``rows``: [(tokens, start, block-table row)] -> logits of each row's last token."""
        toks, pos, sm, bts, qsl = [], [], [], [], [0]
        width = max(len(bt) for _, _, bt in rows)
        for t, start, bt in rows:
            n = t.numel()
            toks.append(t)
            pos.append(torch.arange(start, start + n))
            sm.append(torch.tensor([bt[p // BS] * BS + p % BS for p in range(start, start + n)]))
            bts.append(torch.tensor(bt + [-1] * (width - len(bt)), dtype=torch.int32))
            qsl.append(qsl[-1] + n)
        out = r(torch.cat(toks), torch.cat(pos), slot_mapping=torch.cat(sm),
                block_table=torch.stack(bts), query_start_loc=torch.tensor(qsl))
        return out[torch.tensor(qsl[1:]) - 1]

    def test_both_stores_give_the_same_logits(self):
        V = self.args.vocab_size
        a = torch.randint(0, V, (40,), generator=self.g)
        b = torch.randint(0, V, (40,), generator=self.g)
        c = torch.cat([a[:32], torch.randint(0, V, (9,), generator=self.g)])
        bt_a, bt_b, bt_c = [5, 9, 2, 7], [3, 12, 8, 14], [5, 9, 20, 21]   # c shares a's 2 blocks
        script = [
            [(a, 0, bt_a)],                              # prefill
            [(b[:25], 0, bt_b)], [(b[25:], 25, bt_b)],   # chunked prefill, split group
            [(c[32:], 32, bt_c)],                        # prefix hit on a's blocks
        ]
        logs = {"fp8": [], "bf16": []}
        with torch.inference_mode():
            for name, r in (("fp8", self.fp8), ("bf16", self.bf16)):
                for step in script:
                    logs[name].append(self._call(r, step))
                nxt = [int(logs[name][0][0].argmax()), int(logs[name][2][0].argmax())]
                for k in range(4):                       # a and b decode as one batch
                    out = self._call(r, [(torch.tensor([nxt[0]]), 40 + k, bt_a),
                                         (torch.tensor([nxt[1]]), 40 + k, bt_b)])
                    logs[name].append(out)
                    nxt = [int(out[0].argmax()), int(out[1].argmax())]
        for k, (x, y) in enumerate(zip(logs["fp8"], logs["bf16"])):
            self.assertTrue(torch.equal(x, y), f"call {k}")


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "no CUDA")
class OnCuda(unittest.TestCase):
    """The same claims on a GPU: frexp, the bit-built scales and the E4M3 casts run as
    CUDA kernels there, not as the CPU code above."""

    def test_the_codec_is_exact_and_equals_the_cpu_bytes(self):
        from tnd.kernels.v4_fp8_linear import fp8_round_trip
        from tnd.models.deepseek_v41_window import dequant_window, quant_window
        g = torch.Generator().manual_seed(5)
        mag = torch.exp2(torch.randint(-20, 21, (2000, 1), generator=g).float())
        x = (torch.randn(2000, 512, generator=g) * mag).to(torch.bfloat16)
        v = fp8_round_trip(x.cuda(), 32)
        q, b = quant_window(v)
        self.assertTrue(torch.equal(dequant_window(q, b), v))
        qc, bc = quant_window(v.cpu())
        self.assertTrue(torch.equal(q.cpu().view(torch.uint8), qc.view(torch.uint8)))
        self.assertTrue(torch.equal(b.cpu(), bc))

    def test_the_runner_ab_holds_on_cuda(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        from tnd.models.deepseek_v4_paged_window import V4PagedWindow
        _, args, _, eager = _pair()
        eager = eager.cuda()
        fp8 = V41PagedRunner(eager, num_blocks=32, block_size=BS)
        bf16 = V41PagedRunner(eager, num_blocks=32, block_size=BS)
        bf16.window = V4PagedWindow(len(eager.roles), 33, BS, eager.cfg.head_dim,
                                    device="cuda", dtype=torch.bfloat16, fp8=False)
        g = torch.Generator().manual_seed(11)
        a = torch.randint(0, args.vocab_size, (40,), generator=g)
        bt = torch.tensor([[5, 9, 2, 7]], dtype=torch.int32).cuda()
        outs = []
        with torch.inference_mode():
            for r in (fp8, bf16):
                lg = r(a.cuda(), torch.arange(40).cuda(),
                       slot_mapping=torch.tensor([[5, 9, 2][p // BS] * BS + p % BS
                                                  for p in range(40)]).cuda(),
                       block_table=bt, query_start_loc=torch.tensor([0, 40]).cuda())
                outs.append(lg[-1])
        self.assertTrue(torch.equal(outs[0], outs[1]))


if __name__ == "__main__":
    unittest.main()
