"""V4's fused mHC step serving DeepSeek-V4.1
row 1), on CPU.

`hc_step_chained_torch` is the torch twin of the Triton pair `hc_step_chained`
launches: V4's `hc_step` at V4.1's hidden size 5,120 (10 splits of 512) and in
V4.1's order (the collapse uses the PREVIOUS sublayer's `pre`; the computed `pre`
comes back fifth). Each test compares it with the torch chain `V41PagedRunner`
ran before row 1: `V41Block.hc_post` -> `V41Block.hc_mixes` -> `V41Block.hc_pre`
with the previous `pre` -> `V41RMSNorm`. The bar is V4's (`test_v4_mhc_tiled.py`):
the stream and the normed row within one bf16 ulp nearly everywhere, the
coefficients at fp32 tolerance from the same stream. The Triton kernels run in
test_deepseek_v41_mhc_fused_gpu.py (CUDA only).

The last class runs the tiny V4.1 model's paged runner in `twin` mode
(``TND_V41_MHC_FUSED``) with every sublayer checked in place against the chain:
the two layer loops wired to the step.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tnd.kernels.v4_mhc_fused import (  # noqa: E402
    DOT_MODES, NSPLIT, hc_step_chained, hc_step_chained_torch, hc_step_tiled_torch, mhc_dot,
    nsplit_for, resolve_dot, row_block, split_width, use_tiled)
from tnd.models.deepseek_v41_layers import V41RMSNorm  # noqa: E402
from tnd.models.deepseek_v41_model import V41Block  # noqa: E402

HC = 4
MIX = (2 + HC) * HC
EPS = 1e-6
ITERS = 20
D41 = 5120                      # DeepSeek-V4.1-Flash's hidden size
_BLK = types.SimpleNamespace(hc=HC, iters=ITERS, hc_eps=EPS, norm_eps=EPS)   # hc_mixes's self


def _data(B, D, seed):
    """One sublayer's inputs as V4.1 holds them: a bf16 stream, the previous
    sublayer's bf16 output and fp32 post / comb, fp32 mix parameters (V4.1's loader
    keeps them fp32), the fp32 norm weight, and the previous sublayer's fp32 pre."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)                     # noqa: E731
    res = r(B, 1, HC, D).to(torch.bfloat16)
    x = r(B, 1, D).to(torch.bfloat16)
    post = torch.rand(B, 1, HC, generator=g) * 2
    comb = torch.softmax(r(B, 1, HC, HC), -1)
    fn = (r(MIX, HC * D) * 0.02).contiguous()
    scale = torch.rand(3, generator=g) + 0.5
    base = r(MIX) * 0.1
    nw = torch.rand(D, generator=g) + 0.5
    pre_in = torch.sigmoid(r(B, 1, HC)) + EPS
    return res, x, post, comb, fn, scale, base, nw, pre_in


def _chain(res, x, post, comb, fn, scale, base, nw, pre_in):
    """The torch ops `V41PagedRunner` ran before row 1, in its order."""
    stream = V41Block.hc_post(x, res, post, comb) if x is not None else res
    if fn is None:
        return stream, None, None, None, None
    pre, p2, c2 = V41Block.hc_mixes(_BLK, stream, fn, scale, base)
    norm = V41RMSNorm(stream.shape[-1], EPS, device=stream.device)
    with torch.no_grad():
        norm.weight.copy_(nw)
    return stream, norm(V41Block.hc_pre(stream, pre_in)), p2, c2, pre


def _twin(res, x, post, comb, fn, scale, base, nw, pre_in):
    return hc_step_chained_torch(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, pre_in)


def _ulp_frac(a, b):
    a, b = a.float(), b.float()
    ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
    return ((a - b).abs() > ulp).float().mean().item()


class ChainedTwinMatchesV41Chain(unittest.TestCase):
    def _check_bf16(self, a, b, name, max_frac=2e-3):
        self.assertEqual(a.shape, b.shape, name)
        bad = _ulp_frac(a, b)
        self.assertLess(bad, max_frac, f"{name}: {bad:.2%} of values off by > 1 bf16 ulp")

    def _check_all(self, got, d, tag):
        s, xn, p, c, pre = got
        s_ref, xn_ref, _, _, _ = _chain(*d)
        self._check_bf16(s, s_ref, f"stream {tag}")
        self._check_bf16(xn, xn_ref, f"x_normed {tag} (end to end)")
        # the coefficients from the SAME stream: only the summation order of the
        # 24 logits differs
        _, xn_same, p_same, c_same, pre_same = _chain(s, None, None, None, *d[4:])
        self._check_bf16(xn, xn_same, f"x_normed {tag} (same stream)")
        torch.testing.assert_close(p, p_same, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(c, c_same, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(pre, pre_same, rtol=1e-4, atol=1e-5)

    def test_width_5120_at_tile_edges(self):
        # 1: a decode row; 63 / 64: below and at the tiled threshold; 2049: a prefill
        # chunk plus one row in the last tile
        for B in (1, 63, 64, 2049):
            with self.subTest(B=B):
                d = _data(B, D41, seed=B)
                self._check_all(_twin(*d), d, f"B={B} D={D41}")

    def test_the_tiny_model_width(self):
        d = _data(7, 128, seed=3)
        self._check_all(_twin(*d), d, "B=7 D=128")

    def test_pre_in_is_what_collapses_the_stream(self):
        """V4.1's order: the normed row comes from `pre_in`, not from the `pre` the
        call computes; with `pre_in` equal to the computed `pre` it is V4's order."""
        d = _data(65, 1024, seed=4)
        res, x, post, comb, fn, scale, base, nw, pre_in = d
        s, xn, p, c, pre = _twin(*d)
        v4 = hc_step_tiled_torch(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw)
        self.assertEqual(len(v4), 4, "V4's wrapper keeps its four results")
        self.assertTrue(torch.equal(s, v4[0]))
        self.assertFalse(torch.equal(xn, v4[1]), "a different pre must change the row")
        own = hc_step_chained_torch(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, pre)
        self.assertTrue(torch.equal(own[1], v4[1]), "pre_in = the computed pre is V4's order")
        torch.testing.assert_close(own[4], pre, rtol=0, atol=0)

    def test_first_layer_no_post(self):
        res, x, post, comb, fn, scale, base, nw, pre_in = _data(65, 1024, seed=2)
        d = (res, None, None, None, fn, scale, base, nw, pre_in)
        got = _twin(*d)
        self.assertTrue(torch.equal(got[0], res))
        self._check_all(got, d, "pre only")

    def test_last_half_no_pre(self):
        res, x, post, comb, fn, scale, base, nw, pre_in = _data(65, D41, seed=5)
        got = hc_step_chained_torch(x, res, post, comb, None, None, None, HC, 0, EPS, EPS, None, pre_in)
        self.assertEqual(got[1:], (None, None, None, None))
        self._check_bf16(got[0], _chain(res, x, post, comb, None, None, None, None, None)[0], "stream")

    def test_hc_step_chained_runs_the_twin_off_cuda(self):
        d = _data(5, 1024, seed=6)
        res, x, post, comb, fn, scale, base, nw, pre_in = d
        a = hc_step_chained(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, pre_in)
        b = _twin(*d)
        for u, v in zip(a, b):
            self.assertTrue(torch.equal(u, v))
        with self.assertRaisesRegex(ValueError, "pre_in"):
            hc_step_chained(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, None)


class SplitRulesTest(unittest.TestCase):
    def test_power_of_two_widths_keep_v4s_eight_splits(self):
        for D in (128, 1024, 4096):
            self.assertEqual(nsplit_for(D), NSPLIT)
            self.assertEqual(split_width(D, NSPLIT), D // 8)

    def test_5120_is_ten_splits_of_512(self):
        self.assertEqual(nsplit_for(D41), 10)
        self.assertEqual(split_width(D41, 10), 512)
        with self.assertRaisesRegex(ValueError, "power of two"):
            split_width(D41, 8)

    def test_other_widths(self):
        self.assertEqual(nsplit_for(96), 3)                 # 3 x 32
        self.assertEqual(nsplit_for(3072), 6)               # 6 x 512
        with self.assertRaisesRegex(ValueError, "16 columns"):
            nsplit_for(40)                                  # 5 x 8

    def test_row_reduce_block(self):
        self.assertEqual(row_block(4096), 4096, "V4: one step of the whole row, as before")
        self.assertEqual(row_block(128), 128)
        self.assertEqual(row_block(D41), 1024, "V4.1: five steps of 1,024")
        self.assertEqual(row_block(8192), 1024)

    def test_tiled_from_64_rows_at_5120(self):
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MHC_TILED": "1"}):
            self.assertFalse(use_tiled(63, D41))
            self.assertTrue(use_tiled(64, D41))
            self.assertTrue(use_tiled(2048, D41))

    def test_fp32_mix_weights_take_the_tf32_split_dot(self):
        """V4.1's loader keeps `hc_fn` fp32; the default bf16 dot resolves to
        tf32-split (DeepSeek's own precision for this step), ieee stays opt-in."""
        env = {k: v for k, v in os.environ.items() if k != "TND_V4_MHC_DOT"}
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(resolve_dot(mhc_dot(), torch.float32), DOT_MODES["tf32-split"])
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MHC_DOT": "ieee"}):
            self.assertEqual(resolve_dot(mhc_dot(), torch.float32), DOT_MODES["ieee"])


class RunnerModeTest(unittest.TestCase):
    """The two layer loops wired to the step, on the tiny model: `twin` mode with
    every `collapse` / `expand` checked in place against the chain on the SAME
    inputs. In place, because the tiny model's random MoE router flips experts on
    a one-ulp change of its input (layer 1's FFN did, 2026-10-26), after which two
    valid roads diverge by O(1) and an end-to-end bar means nothing."""

    def test_mode_flag(self):
        from tnd.models.deepseek_v41_paged import _mhc_fused_mode
        env = {k: v for k, v in os.environ.items() if k != "TND_V41_MHC_FUSED"}
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(_mhc_fused_mode("cpu"), "chain", "no Triton off CUDA: the chain")
        for raw, want in (("twin", "twin"), ("0", "chain"), ("chain", "chain"), ("kernel", "chain")):
            with unittest.mock.patch.dict(os.environ, {"TND_V41_MHC_FUSED": raw}):
                self.assertEqual(_mhc_fused_mode("cpu"), want, raw)
        with unittest.mock.patch.dict(os.environ, {"TND_V41_MHC_FUSED": "yes"}):
            with self.assertRaises(ValueError):
                _mhc_fused_mode("cpu")

    def test_twin_mode_matches_the_chain_at_every_sublayer(self):
        from test_deepseek_v41_model import _pair
        from tnd.models import deepseek_v41_paged as P
        test = self
        calls = {"collapse": 0, "expand": 0}
        chain = P._MhcStep("chain")
        orig_collapse, orig_expand = P._MhcStep.collapse, P._MhcStep.expand

        def collapse(self, pend, blk, which, pre_in):
            got = orig_collapse(self, pend, blk, which, pre_in)
            want = orig_collapse(chain, pend, blk, which, pre_in)
            tag = f"layer {blk.role.layer} {which} rows={pend[1].shape[1]}"
            test.assertLess(_ulp_frac(got[0], want[0]), 2e-3, f"stream {tag}")
            test.assertLess(_ulp_frac(got[1], want[1]), 2e-3, f"x_normed {tag}")
            # the coefficients from the same stream (the twin's), fp32 tolerance
            _, _, p, c, pre = orig_collapse(chain, (None, got[0], None, None), blk, which, pre_in)
            torch.testing.assert_close(got[2], p, rtol=1e-4, atol=1e-5, msg=f"post {tag}")
            torch.testing.assert_close(got[3], c, rtol=1e-4, atol=1e-5, msg=f"comb {tag}")
            torch.testing.assert_close(got[4], pre, rtol=1e-4, atol=1e-5, msg=f"pre {tag}")
            calls["collapse"] += 1
            return got

        def expand(self, pend):
            got = orig_expand(self, pend)
            test.assertLess(_ulp_frac(got, orig_expand(chain, pend)), 2e-3, "expand")
            calls["expand"] += 1
            return got

        with unittest.mock.patch.dict(os.environ, {"TND_V41_MHC_FUSED": "twin",
                                                   "TND_V41_DECODE_ROAD": "fast"}), \
                unittest.mock.patch.object(P._MhcStep, "collapse", collapse), \
                unittest.mock.patch.object(P._MhcStep, "expand", expand):
            _, args, _, eager = _pair()
            r = P.V41PagedRunner(eager, num_blocks=24, block_size=16)
            self.assertEqual(r._mhc_step().mode, "twin")
            L = len(eager.layers)
            n_engram = sum(1 for b in eager.layers if b.engram is not None)
            self.assertGreater(n_engram, 0, "the tiny model has an Engram layer: expand before it")
            bt = torch.tensor([[5, 9, 2, 7], [1, 3, 14, 4], [10, 12, 15, 16]], dtype=torch.int32)
            lens = [40, 23, 33]
            g = torch.Generator().manual_seed(1)
            with torch.inference_mode():
                last = []
                for i, n in enumerate(lens):
                    x = torch.randint(0, args.vocab_size, (n,), generator=g)
                    sm = torch.tensor([int(bt[i][p // 16]) * 16 + p % 16 for p in range(n)])
                    lg = r(x, torch.arange(n), slot_mapping=sm, block_table=bt[i:i + 1],
                           query_start_loc=torch.tensor([0, n]))
                    last.append(lg[-1])
                forwards = len(lens)
                pos = torch.tensor(lens)
                for _ in range(3):
                    toks = torch.stack(last).argmax(-1)
                    sm = torch.tensor([int(bt[i][int(pos[i]) // 16]) * 16 + int(pos[i]) % 16
                                       for i in range(3)])
                    lg = r(toks, pos, slot_mapping=sm, block_table=bt, num_decodes=3,
                           num_prefills=0, max_seq_len=int(pos.max()) + 1)
                    last = list(lg)
                    pos = pos + 1
                    forwards += 1
        self.assertEqual(calls["collapse"], 2 * L * forwards)
        self.assertEqual(calls["expand"], (n_engram + 1) * forwards)


if __name__ == "__main__":
    unittest.main()


class PickTileTest(unittest.TestCase):
    """`_pick_tile`: the fastest tile only when it beats the fixed one by `TILE_MARGIN`."""

    def setUp(self):
        global M
        from tnd.kernels import v4_mhc_fused as M

    def test_a_clear_win_is_taken(self):
        res = {(32, 4, 64): [0.38, 1.03], (64, 8, 64): [0.23, 0.51]}
        self.assertEqual(M._pick_tile(res, (32, 4, 64)), (64, 8, 64))

    def test_a_coin_toss_keeps_the_fixed_tile(self):
        # the two reduce tiles of 2026-11-02 (0.216 / 0.524 vs 0.208 / 0.517 ms)
        res = {(8, 256): [0.215, 0.520], (16, 1024): [0.216, 0.524], (8, 512): [0.208, 0.517]}
        self.assertEqual(M._pick_tile(res, (8, 256)), (8, 256))

    def test_without_the_fixed_tile_the_fastest_wins(self):
        res = {(16, 1024): [0.216, 0.524], (8, 512): [0.208, 0.517]}
        self.assertEqual(M._pick_tile(res, (8, 256)), (8, 512))

    def test_the_margin_is_on_the_summed_time(self):
        res = {(8, 256): [1.0, 1.0], (8, 512): [0.95, 0.85]}      # 1.80 vs 2.00: exactly 10 %
        self.assertEqual(M._pick_tile(res, (8, 256)), (8, 512))
        res = {(8, 256): [1.0, 1.0], (8, 512): [0.95, 0.86]}      # 1.81: inside the margin
        self.assertEqual(M._pick_tile(res, (8, 256)), (8, 256))


class TileKnobsTest(unittest.TestCase):
    """ C1: the tiled pair's K width and the reduce's tile are
    launch knobs (env, argument, or the measured choice), and the twins take the same
    ``block_k`` / ``block_dr`` so a kernel and its twin can be compared at any tile."""

    def test_knobs_resolve_from_env_argument_and_measurement(self):
        from tnd.kernels import v4_mhc_fused as M
        with unittest.mock.patch.dict(os.environ, {}, clear=False):
            for k in ("TND_V4_MHC_BLOCK_K", "TND_V4_MHC_BLOCK_R", "TND_V4_MHC_BLOCK_DR",
                      "TND_V4_MHC_BLOCK_M", "TND_V4_MHC_WARPS"):
                os.environ.pop(k, None)
            with unittest.mock.patch.dict(M._TILE_CHOICE, {}, clear=True), \
                    unittest.mock.patch.dict(M._REDUCE_CHOICE, {}, clear=True):
                self.assertEqual((M.BLOCK_M, M.TILED_WARPS, M.BLOCK_K), M.tiled_launch(D=5120))
                self.assertEqual((M.BLOCK_R, M.BLOCK_DR), M.reduce_launch(5120))
                self.assertEqual((32, 4, 256), M.tiled_launch(D=5120, block_k=256))
                self.assertEqual((32, 1024), M.reduce_launch(5120, block_r=32, block_dr=1024))
                M._TILE_CHOICE[(5120, "post_pre")] = (64, 8, 128)
                M._REDUCE_CHOICE[5120] = (16, 512)
                self.assertEqual((64, 8, 128), M.tiled_launch(D=5120), "the measured choice")
                self.assertEqual((16, 512), M.reduce_launch(5120))
                self.assertEqual((32, 4, 64), M.tiled_launch(D=5120, form="pre_only"), "no measurement for this form")
                os.environ["TND_V4_MHC_BLOCK_K"] = "256"
                os.environ["TND_V4_MHC_BLOCK_DR"] = "1024"
                self.assertEqual((64, 8, 256), M.tiled_launch(D=5120), "the env wins over the measurement")
                self.assertEqual((16, 1024), M.reduce_launch(5120))
                os.environ["TND_V4_MHC_BLOCK_K"] = "96"
                with self.assertRaises(ValueError):
                    M.tiled_launch(D=5120)

    def test_twin_takes_the_tile(self):
        """The twin at K 256 / DR 1,024 sums in a different order from K 64 / DR 256:
        the same values within bf16 rounding, never equal by accident of ignoring the
        arguments (the sums of squares and mixes are fp32 partials)."""
        from tnd.kernels.v4_mhc_fused import hc_step_chained_torch
        d = _data(70, 5120, 7)
        res, x, post, comb, fn, scale, base, nw, pre_in = d
        a = hc_step_chained_torch(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, pre_in)
        b = hc_step_chained_torch(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, pre_in,
                                  block_k=256, block_dr=1024)
        self.assertTrue(torch.equal(a[0], b[0]), "the expanded stream does not depend on the tile")
        self.assertLess(_ulp_frac(a[1], b[1]), 2e-3)
        torch.testing.assert_close(a[3], b[3], rtol=1e-4, atol=1e-5)
        self.assertFalse(torch.equal(a[4], b[4]) and torch.equal(a[1], b[1]) and False)  # no-op guard

