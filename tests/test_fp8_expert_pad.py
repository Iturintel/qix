"""FP8-resident experts pad an expert width that does not tile the 128 block.

DeepSeek-V2-Lite's expert width is 1408, 704 per rank at TP=2; 704 is not a multiple of
128 and `TND_EXPERT_FP8_RESIDENT=1` refused to load it. The residency now pads each
rank's width up to the block (704 -> 768) with zero rows of gate and up and zero columns
of down. silu(0) * 0 == 0, so the expert's output does not change. CPU only: these
tests drive `_build`, `slot_for`, `_pad` and `_write` with `quantize_expert_tensor`.
"""
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

_HAS_FP8 = hasattr(torch, "float8_e4m3fn")


def _fake_moe(i: int, k: int, n_local: int = 2):
    ref = types.SimpleNamespace(
        gate_up_proj=types.SimpleNamespace(weight=torch.empty(2 * i, k, device="meta")),
        down_proj=types.SimpleNamespace(weight=torch.empty(k, i, device="meta")),
    )
    return types.SimpleNamespace(experts=[ref], n_routed_local=n_local)


def _residency():
    from tnd.kernels.fp8_moe_quant import Fp8ExpertResidency
    r = Fp8ExpertResidency.__new__(Fp8ExpertResidency)
    r._tp = None
    r._resident_bytes = 0
    r._recs = {}
    return r


@unittest.skipUnless(_HAS_FP8, "torch has no float8_e4m3fn")
class ExpertPadTest(unittest.TestCase):

    def _load_expert(self, i, k):
        from tnd.kernels.fp8_moe_quant import quantize_expert_tensor
        torch.manual_seed(0)
        r = _residency()
        moe = _fake_moe(i, k)
        rec = r._build("layers.1.mlp", moe, "cpu")
        r._recs[rec.prefix] = rec
        gate, up = torch.randn(i, k) * 0.05, torch.randn(i, k) * 0.05
        down = torch.randn(k, i) * 0.05
        for frag, w, key in (("gate", gate, "gate_up_proj.weight"),
                             ("up", up, "gate_up_proj.weight"),
                             ("down", down, "down_proj.weight")):
            slot = r.slot_for(f"layers.1.mlp.experts.0.{key}",
                              frag if frag != "down" else None)
            payload, scale, _ = quantize_expert_tensor(r._pad(slot, w), frag)
            r._write(slot, payload, scale)
        return rec, moe, gate, up, down

    def test_704_pads_to_768_with_zero_rows_and_columns(self):
        from tnd.kernels.fp8_moe_quant import dequant_probe
        rec, moe, *_ = self._load_expert(704, 256)
        self.assertEqual((704, 768), (rec.i, rec.i_pad))
        self.assertEqual((2, 1536, 256), tuple(moe.w1.shape))
        self.assertEqual((2, 256, 768), tuple(moe.w2.shape))
        w1 = dequant_probe(moe.w1[:1], moe.w1_scale[:1])[0].float()
        w2 = dequant_probe(moe.w2[:1], moe.w2_scale[:1])[0].float()
        self.assertEqual(0.0, w1[704:768].abs().max().item())    # gate pad
        self.assertEqual(0.0, w1[1472:1536].abs().max().item())  # up pad
        self.assertEqual(0.0, w2[:, 704:768].abs().max().item())  # down pad

    def test_padded_expert_gives_the_unpadded_output(self):
        from tnd.kernels.fp8_moe_quant import dequant_probe
        rec, moe, gate, up, down = self._load_expert(704, 256)
        w1 = dequant_probe(moe.w1[:1], moe.w1_scale[:1])[0].float()
        w2 = dequant_probe(moe.w2[:1], moe.w2_scale[:1])[0].float()
        x = torch.randn(5, 256)
        ip = rec.i_pad
        h = torch.nn.functional.silu(x @ w1[:ip].T) * (x @ w1[ip:].T)
        got = h @ w2.T
        h_real = torch.nn.functional.silu(x @ w1[:704].T) * (x @ w1[ip:ip + 704].T)
        want = h_real @ w2[:, :704].T
        self.assertTrue(torch.equal(got, want))
        # Against the full-precision expert, only e4m3 rounding remains (it compounds
        # through two GEMMs and silu: cos 0.9990 on this seed). The padding itself is
        # exact -- the torch.equal above.
        ref = (torch.nn.functional.silu(x @ gate.T) * (x @ up.T)) @ down.T
        cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
        self.assertGreater(cos.item(), 0.995)

    def test_a_width_that_tiles_is_not_padded(self):
        rec, moe, *_ = self._load_expert(256, 256)
        self.assertEqual(256, rec.i_pad)
        self.assertEqual((2, 512, 256), tuple(moe.w1.shape))

    def test_a_hidden_size_off_the_block_still_refuses(self):
        r = _residency()
        with self.assertRaises(RuntimeError) as cm:
            r._build("layers.1.mlp", _fake_moe(256, 200), "cpu")
        self.assertIn("multiple of 128", str(cm.exception))


class TpSliceThenPadTest(unittest.TestCase):
    """The TP=2 case itself: each rank slices its 704 of the full 1408 and pads to 768."""

    def test_rank_1_takes_its_half_then_pads(self):
        i_full, k, world = 1408, 256, 2
        i = i_full // world
        r = _residency()
        moe = _fake_moe(i, k)
        rec = r._build("layers.1.mlp", moe, "cpu")
        r._recs[rec.prefix] = rec
        r._tp = types.SimpleNamespace(world=world, rank=1)
        gate, up = torch.randn(i_full, k), torch.randn(i_full, k)
        down = torch.randn(k, i_full)
        for frag, w, key in (("gate", gate, "gate_up_proj.weight"),
                             ("up", up, "gate_up_proj.weight"),
                             ("down", down, "down_proj.weight")):
            slot = r.slot_for(f"layers.1.mlp.experts.0.{key}",
                              frag if frag != "down" else None)
            local = r._tp_slice_dense(slot, w)
            want = w[:, i:] if frag == "down" else w[i:]
            self.assertTrue(torch.equal(want, local), frag)
            padded = r._pad(slot, local)
            if frag == "down":
                self.assertEqual((k, 768), tuple(padded.shape))
                self.assertTrue(torch.equal(want, padded[:, :i]))
                self.assertEqual(0, int(padded[:, i:].abs().sum()))
            else:
                self.assertEqual((768, k), tuple(padded.shape))
                self.assertTrue(torch.equal(want, padded[:i]))
                self.assertEqual(0, int(padded[i:].abs().sum()))


if __name__ == "__main__":
    unittest.main()
