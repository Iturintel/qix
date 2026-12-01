"""The tiled mHC step, on CPU.

`hc_step_tiled_torch` repeats the tiled Triton pair's arithmetic in torch: zero
rows up to whole BLOCK_M tiles, split partials, the hidden dim walked BLOCK_K
columns a step, Sinkhorn on [rows, hc, hc] tiles, and the reduce + RMSNorm in
BLOCK_DR-column steps. Each test compares it with the torch path the fused step
replaces: `hc_post` -> `hc_pre` -> weighted RMSNorm from `tnd.kernels.mhc`.
The Triton kernels themselves run in test_v4_mhc_tiled_gpu.py (CUDA only).
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v4_mhc_fused import (  # noqa: E402
    BLOCK_K, BLOCK_M, DOT_MODES, NSPLIT, TILED_MIN_ROWS, hc_step_tiled_torch, mhc_dot,
    mhc_tiled_on, resolve_dot, tiled_launch, use_tiled)

HC = 4
MIX = (2 + HC) * HC
EPS = 1e-6
ITERS = 20


def _data(B, D, seed, fn_dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)                     # noqa: E731
    res = r(B, 1, HC, D).to(torch.bfloat16)
    x = r(B, 1, D).to(torch.bfloat16)
    post = torch.rand(B, 1, HC, generator=g) * 2
    comb = torch.softmax(r(B, 1, HC, HC), -1)
    fn = (r(MIX, HC * D) * 0.02).to(fn_dtype).contiguous()
    scale = torch.rand(3, generator=g) + 0.5
    base = r(MIX) * 0.1
    nw = torch.rand(D, generator=g) + 0.5
    return res, x, post, comb, fn, scale, base, nw


def _ref(res, x, post, comb, fn, scale, base, nw):
    from tnd.kernels.mhc import hc_post, hc_pre
    stream = hc_post(x, res, post, comb) if x is not None else res
    if fn is None:
        return stream, None, None, None
    y, p2, c2 = hc_pre(stream, fn, scale, base, HC, ITERS, EPS, EPS)
    h = y.float()
    h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + EPS)
    return stream, (h * nw).to(y.dtype), p2, c2


def _twin(res, x, post, comb, fn, scale, base, nw):
    return hc_step_tiled_torch(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw)


class TiledTwinMatchesTorchPath(unittest.TestCase):
    def _check_bf16(self, a, b, name, max_frac=2e-3):
        # the same bar as HcStepTest in test_v4_decode_fused.py: equal up to one
        # bf16 ulp nearly everywhere (only the summation order differs)
        a, b = a.float(), b.float()
        ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
        bad = ((a - b).abs() > ulp).float().mean().item()
        self.assertLess(bad, max_frac, f"{name}: {bad:.2%} of values off by > 1 bf16 ulp")

    def _check_all(self, got, d, B):
        """Two comparisons, so that a bf16 rounding flip in the stream is not
        charged to the mix logits:
        * end to end against the torch path: the stream and x_normed at the
          bf16-ulp bar the row kernels' GPU tests use;
        * `hc_pre` + norm run on the twin's OWN stream: post and comb at fp32
          tolerance, x_normed at the bf16-ulp bar. From the same stream only the
          summation order of the logits differs."""
        res, x, post, comb, fn, scale, base, nw = d
        s, xn, p, c = got
        s_ref, xn_ref, _, _ = _ref(*d)
        self.assertEqual(s.shape, s_ref.shape)
        self._check_bf16(s, s_ref, f"stream B={B}")
        self.assertEqual(xn.shape, xn_ref.shape)
        self._check_bf16(xn, xn_ref, f"x_normed B={B} (end to end)")
        _, xn_same, p_same, c_same = _ref(s, None, None, None, fn, scale, base, nw)
        self._check_bf16(xn, xn_same, f"x_normed B={B} (same stream)")
        self.assertEqual(p.shape, p_same.shape)
        self.assertEqual(c.shape, c_same.shape)
        torch.testing.assert_close(p, p_same, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(c, c_same, rtol=1e-4, atol=1e-5)

    def test_post_then_pre_at_tile_edges(self):
        # 1 and 63: one partial tile; 64: two whole tiles; 2,048: a prefill chunk;
        # 2,049: one row in the last tile
        for B in (1, 63, 64, 2048, 2049):
            with self.subTest(B=B):
                d = _data(B, 1024, seed=B)
                self._check_all(_twin(*d), d, B)

    def test_hidden_4096_walks_eight_dot_steps_per_split(self):
        D = 4096
        self.assertEqual(D // NSPLIT // BLOCK_K, 8)
        B = 2 * BLOCK_M + 2
        d = _data(B, D, seed=11)
        self._check_all(_twin(*d), d, B)

    def test_bf16_parameters_as_the_loader_leaves_them(self):
        res, x, post, comb, fn, scale, base, nw = _data(130, 1024, seed=5, fn_dtype=torch.bfloat16)
        scale, base, nw = (t.to(torch.bfloat16) for t in (scale, base, nw))
        d = (res, x, post, comb, fn, scale, base, nw)
        self._check_all(_twin(*d), d, 130)

    def test_pre_only_first_layer(self):
        res, x, post, comb, fn, scale, base, nw = _data(65, 1024, seed=2)
        got = hc_step_tiled_torch(None, res, None, None, fn, scale, base, HC, ITERS, EPS, EPS, nw)
        self.assertTrue(torch.equal(got[0], res))
        self._check_all(got, (res, None, None, None, fn, scale, base, nw), 65)

    def test_post_only_last_half(self):
        res, x, post, comb, fn, scale, base, nw = _data(65, 1024, seed=3)
        s, xn, p, c = hc_step_tiled_torch(x, res, post, comb, None, None, None, HC, 0, EPS, EPS, None)
        self.assertIsNone(xn)
        self.assertIsNone(p)
        self._check_bf16(s, _ref(res, x, post, comb, None, None, None, None)[0], "stream")

    def test_comb_is_doubly_stochastic(self):
        # catches a swapped row / column axis in the [rows, hc, hc] Sinkhorn: the
        # last pass is a column pass, so columns sum to 1 and rows nearly so
        d = _data(70, 256, seed=7)
        c = _twin(*d)[3]
        torch.testing.assert_close(c.sum(-2), torch.ones_like(c.sum(-2)), rtol=0, atol=1e-5)
        torch.testing.assert_close(c.sum(-1), torch.ones_like(c.sum(-1)), rtol=0, atol=1e-3)


class TiledDispatchTest(unittest.TestCase):
    def test_on_by_default(self):
        """Default ON since 2026-10-13; ``TND_V4_MHC_TILED=0`` keeps the row kernels."""
        with unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V4_MHC_TILED", None)
            self.assertTrue(mhc_tiled_on())
            self.assertTrue(use_tiled(2048, 4096))
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MHC_TILED": "0"}):
            self.assertFalse(use_tiled(2048, 4096))

    def test_on_from_tiled_min_rows(self):
        self.assertEqual(TILED_MIN_ROWS, 64)
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MHC_TILED": "1"}):
            self.assertTrue(mhc_tiled_on())
            self.assertFalse(use_tiled(1, 4096), "a decode row keeps the row kernels")
            self.assertFalse(use_tiled(63, 4096))
            self.assertTrue(use_tiled(64, 4096))
            self.assertTrue(use_tiled(2048, 4096))

    def test_a_split_too_narrow_for_tl_dot_keeps_the_row_kernels(self):
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MHC_TILED": "1"}):
            self.assertFalse(use_tiled(2048, 64))          # 64 / 8 = 8 columns per split
            self.assertTrue(use_tiled(2048, 128))          # 16 columns per split

    def test_any_other_value_is_off(self):
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MHC_TILED": "0"}):
            self.assertFalse(use_tiled(2048, 4096))
        with unittest.mock.patch.dict(os.environ, {"TND_V4_MHC_TILED": "true"}):
            self.assertFalse(use_tiled(2048, 4096))


class MixDotModeTest(unittest.TestCase):
    """`TND_V4_MHC_DOT` and the tile switches
    M1): parsed strictly, and a bf16 dot never rounds an fp32 `hc_fn`."""

    def _env(self, **kv):
        env = {k: v for k, v in os.environ.items()
               if k not in ("TND_V4_MHC_DOT", "TND_V4_MHC_BLOCK_M", "TND_V4_MHC_WARPS")}
        env.update(kv)
        return unittest.mock.patch.dict(os.environ, env, clear=True)

    def test_default_is_the_validated_bf16_dot(self):
        # bf16 = the dot every GPU-validated V4 number used; ieee (#870) is opt-in.
        with self._env():
            self.assertEqual("bf16", mhc_dot())
        with self._env(TND_V4_MHC_DOT=" "):
            self.assertEqual("bf16", mhc_dot())
        with self._env(TND_V4_MHC_DOT="ieee"):
            self.assertEqual("ieee", mhc_dot())

    def test_every_named_mode_is_accepted(self):
        for name in DOT_MODES:
            with self._env(TND_V4_MHC_DOT=name):
                self.assertEqual(name, mhc_dot())

    def test_a_typo_raises_and_names_the_choices(self):
        with self._env(TND_V4_MHC_DOT="tf-32"):
            with self.assertRaisesRegex(ValueError, "tf32-split"):
                mhc_dot()
        with self.assertRaises(ValueError):
            resolve_dot("fp16", torch.bfloat16)

    def test_codes_are_distinct_and_ieee_is_zero(self):
        self.assertEqual(0, DOT_MODES["ieee"])
        self.assertEqual(len(DOT_MODES), len(set(DOT_MODES.values())))

    def test_a_bf16_dot_with_fp32_weights_takes_tf32_split(self):
        for name in ("bf16", "bf16-split"):
            self.assertEqual(DOT_MODES[name], resolve_dot(name, torch.bfloat16))
            self.assertEqual(DOT_MODES["tf32-split"], resolve_dot(name, torch.float32))
        for name in ("ieee", "tf32", "tf32-split"):
            self.assertEqual(DOT_MODES[name], resolve_dot(name, torch.float32))

    def test_tile_defaults_env_and_arguments(self):
        with self._env():
            self.assertEqual((BLOCK_M, 4, 64), tiled_launch())
        with self._env(TND_V4_MHC_BLOCK_M="64", TND_V4_MHC_WARPS="8"):
            self.assertEqual((64, 8, 64), tiled_launch())
            self.assertEqual((128, 2, 64), tiled_launch(128, 2), "arguments win over the env")
        with self._env(TND_V4_MHC_BLOCK_K="256"):
            self.assertEqual((BLOCK_M, 4, 256), tiled_launch())
            self.assertEqual((BLOCK_M, 4, 128), tiled_launch(block_k=128), "arguments win over the env")

    def test_tile_values_outside_the_choices_raise(self):
        for kv in ({"TND_V4_MHC_BLOCK_M": "48"}, {"TND_V4_MHC_BLOCK_M": "8"},
                   {"TND_V4_MHC_WARPS": "3"}, {"TND_V4_MHC_WARPS": "four"},
                   {"TND_V4_MHC_BLOCK_K": "96"}):
            with self._env(**kv):
                with self.assertRaises(ValueError):
                    tiled_launch()
        with self.assertRaises(ValueError):
            tiled_launch(block_m=96)


if __name__ == "__main__":
    unittest.main()


def test_the_switch_is_the_measured_crossover(monkeypatch):
    """`calibrate_tiled` sets the tiled-from row count to the smallest measured size
    from which the tiled pair wins at every larger size; never when it loses at the
    largest. Timings are injected: (row, tiled) ms per size."""
    import torch as _t
    from tnd.kernels import v4_mhc_fused as M

    def run(table):
        calls = iter([v for B in M.CALIBRATE_ROWS for v in table[B]])
        monkeypatch.setattr(M, "_time_ms", lambda fn, reps=5: next(calls))
        monkeypatch.setattr(M, "hc_step", lambda *a, **k: None)
        fn = _t.zeros(24, 4 * 64)
        M.calibrate_tiled(fn, None, None, 4, 0, 0.0, 0.0, None)
        return M._TILED_FROM[64]

    # 2026-10-16 decode shapes: row kernels win up to 1,024 rows, tiled from 2,048
    t = {B: (1.0, 6.0) if B <= 1024 else (10.0, 5.0) for B in M.CALIBRATE_ROWS}
    assert run(t) == 2048
    # a win at 64 rows that does not hold at 128 does not move the switch down
    t[64] = (2.0, 1.0)
    assert run(t) == 2048
    # tiled never wins at the largest size: never tiled
    t[8192] = (5.0, 9.0)
    assert run(t) >= 1 << 62
    M._TILED_FROM.clear()


class TileChoiceTest(unittest.TestCase):
    """F2 of `tiled_launch` takes the measured
    tile for the hidden size AND form when nothing pins one; an env flag or an
    explicit argument still wins; another hidden size or an unmeasured form
    keeps the fixed tile. The grids never offer BLOCK_M 64 to the PRE-only
    form (it faults there) nor 128 to any (shared memory)."""

    def test_the_grids_keep_the_faulting_tiles_out(self):
        from tnd.kernels import v4_mhc_fused as M
        self.assertNotIn(64, {bm for bm, _ in M.TILE_GRIDS["pre_only"]})
        for form, grid in M.TILE_GRIDS.items():
            self.assertNotIn(128, {bm for bm, _ in grid}, form)
        self.assertIn((64, 8), M.TILE_GRIDS["post_pre"])

    def test_measured_tile_is_taken_unless_pinned(self):
        from tnd.kernels import v4_mhc_fused as M
        with unittest.mock.patch.dict(M._TILE_CHOICE, {(4096, "post_pre"): (128, 8, 128),
                                                        (4096, "pre_only"): (16, 8, 64)}, clear=True), \
                unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V4_MHC_BLOCK_M", None)
            os.environ.pop("TND_V4_MHC_WARPS", None)
            os.environ.pop("TND_V4_MHC_BLOCK_K", None)
            self.assertEqual((128, 8, 128), M.tiled_launch(D=4096))
            self.assertEqual((16, 8, 64), M.tiled_launch(D=4096, form="pre_only"))
            self.assertEqual((M.BLOCK_M, M.TILED_WARPS, M.BLOCK_K), M.tiled_launch(D=4096, form="post_only"))
            self.assertEqual((M.BLOCK_M, M.TILED_WARPS, M.BLOCK_K), M.tiled_launch(D=2048))
            self.assertEqual((M.BLOCK_M, M.TILED_WARPS, M.BLOCK_K), M.tiled_launch())
            self.assertEqual((64, 8, 128), M.tiled_launch(block_m=64, D=4096))
            os.environ["TND_V4_MHC_BLOCK_M"] = "16"
            self.assertEqual((16, 8, 128), M.tiled_launch(D=4096))


class V4TileSweepHasTheMargin(unittest.TestCase):
    """`V4ForCausalLM._calibrate_mhc` takes V4.1's form of the tile sweep (the reduce tile
    and the 10 % margin) unless ``TND_V4_MHC_TILE_SWEEP=0``
    asks for the 2026-10-27 form (the grids at K 64, the fastest tile taken outright, no
    reduce sweep), whose per-rank coin toss made two servers of one build serve different
    greedy text on 2026-11-02."""

    def _calls(self, env):
        import types
        from tnd.kernels import v4_mhc_fused as M
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        blk = types.SimpleNamespace(hc_ffn_fn=types.SimpleNamespace(is_cuda=True, shape=(24, 256)),
                                    hc_ffn_scale=None, hc_ffn_base=None, hc_mult=4, hc_sinkhorn_iters=0,
                                    norm_eps=0.0, hc_eps=0.0, ffn_norm_weight=None)
        rn = types.SimpleNamespace(stack=types.SimpleNamespace(blocks=[blk]))
        seen = []
        with unittest.mock.patch.dict(os.environ, env, clear=False), \
                unittest.mock.patch.object(M, "mhc_tiled_on", return_value=True), \
                unittest.mock.patch.object(M, "calibrate_tiled", return_value={}), \
                unittest.mock.patch.dict(M._TILED_FROM, {64: 2048}), \
                unittest.mock.patch.object(M, "calibrate_tile", side_effect=lambda *a, **k: seen.append(k) or {}):
            for k in ("TND_V4_MHC_BLOCK_M", "TND_V4_MHC_WARPS"):
                os.environ.pop(k, None)
            if "TND_V4_MHC_TILE_SWEEP" not in env:
                os.environ.pop("TND_V4_MHC_TILE_SWEEP", None)
            V4ForCausalLM._calibrate_mhc(rn)
        return seen

    def test_the_margin_form_by_default(self):
        (kw,) = self._calls({})
        self.assertEqual(kw, {})

    def test_zero_keeps_the_plain_argmin(self):
        (kw,) = self._calls({"TND_V4_MHC_TILE_SWEEP": "0"})
        self.assertEqual(kw, dict(reduce_tiles=(), margin=0.0))
