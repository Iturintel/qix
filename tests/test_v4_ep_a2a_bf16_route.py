"""DeepSeek-V4's experts over FlashInfer's MoE all-to-all when they take BF16, CPU-only.

`V4MoE._forward_a2a` (the default EP exchange for ranks with peers) handed every received
row to `V4StackedExperts.forward_fi_local`, which reads only the two weight layouts of the
sm_100 family's FlashInfer kernels. On an sm_120 GPU (RTX PRO 6000) the stacks keep the
checkpoint's "halves" layout for the tile and the pair-GEMV, so the first EP forward raised
"the all-to-all expert call needs the interleave64 or the trtllm w13 layout" on both ranks
(2x RTX PRO 6000, a 16-expert test model, engine 4a99d7eba, 2026-12-04).

`_forward_a2a` now asks `_deepep_fi_local`, as DeepEP's exchange does. Where it is False, BF16
travels and the stacked experts' own forward runs on LOCAL ids (`_forward_a2a_bf16`). An
in-process group of threads stands in for FlashInfer's `MoeAlltoAll`, with the contract the
layer relies on: one received row per (source rank, token) that has at least one expert on
this rank, every payload ``[world, rows, *]``, and the rows no token filled holding NaN
activations and the invalid expert id, so a missing mask shows up as a non-finite number.

    CUDA_VISIBLE_DEVICES=-1 python -m pytest tests/test_v4_ep_a2a_bf16_route.py -v
"""
from __future__ import annotations

import os
import sys
import threading
import types
import unittest
import unittest.mock as mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_moe import V4MoE  # noqa: E402
from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts  # noqa: E402

E, K, D, I = 8, 3, 128, 64       # toy V4: 8 experts, top-3
ROWS = 8                         # the group's agreed per-rank bound (the convoy's T_group)


class _FakeGroup:
    def __init__(self, world):
        self.world = world
        self.barrier = threading.Barrier(world)
        self.sent = [None] * world
        self.back = [None] * world


class _FakeA2A:
    """`flashinfer.comm.MoeAlltoAll` as `_forward_a2a` uses it."""

    def __init__(self, group, rank, n_experts):
        self.group, self.rank, self.E = group, rank, n_experts
        self._state = types.SimpleNamespace(phase="idle")
        self.payloads = None

    def dispatch(self, ids, payloads, rows, invalid_token_expert_id, expert_id_payload_index):
        assert self._state.phase == "idle", "dispatch called twice without combine"
        self._state.phase = "dispatched"
        self.payloads = payloads
        g, W = self.group, self.group.world
        g.sent[self.rank] = (ids, payloads, rows)
        g.barrier.wait()
        assert len({s[2] for s in g.sent}) == 1, "every rank must pass the same bound"
        loc = self.E // W
        lo, hi = self.rank * loc, (self.rank + 1) * loc
        recv = []
        for p, pay in enumerate(payloads):
            shape = (W, rows) + tuple(pay.shape[1:])
            if p == expert_id_payload_index:
                recv.append(torch.full(shape, invalid_token_expert_id, dtype=pay.dtype))
            elif pay.is_floating_point():
                recv.append(torch.full(shape, float("nan"), dtype=pay.dtype))
            else:
                recv.append(torch.zeros(shape, dtype=pay.dtype))
        self.origin = []
        for s in range(W):
            sids, spay, _ = g.sent[s]
            slot = 0
            for t in range(sids.shape[0]):
                if bool(((sids[t] >= lo) & (sids[t] < hi)).any()):
                    for p in range(len(spay)):
                        recv[p][s, slot] = spay[p][t]
                    self.origin.append((s, slot, t))
                    slot += 1
        g.barrier.wait()
        self.recv = recv
        return recv

    def get_combine_payload_tensor_in_workspace(self, rows, dim, dtype):
        self.workspace = torch.full((self.group.world, rows, dim), float("nan"), dtype=dtype)
        return self.workspace

    def combine(self, out, rows, payload_in_workspace):
        assert payload_in_workspace and out.data_ptr() == self.workspace.data_ptr()
        assert tuple(out.shape) == tuple(self.workspace.shape)
        g, W = self.group, self.group.world
        g.back[self.rank] = (out, self.origin)
        g.barrier.wait()
        y = torch.zeros(rows, out.shape[-1], dtype=torch.float32)
        for r in range(W):
            o, origin = g.back[r]
            for s, slot, t in origin:
                if s == self.rank:
                    y[t] += o[s, slot].float()
        g.barrier.wait()
        self._state.phase = "idle"
        return y.to(out.dtype)


def _full_stack():
    se = V4StackedExperts(E, D, I, swiglu_limit=10.0, layout="halves")
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name in ("w13_packed", "w2_packed"):
            b = getattr(se, name)
            b.copy_(torch.randint(0, 256, b.shape, dtype=torch.uint8, generator=g))
        for name in ("w13_scale", "w2_scale"):
            b = getattr(se, name)
            b.copy_(torch.randint(122, 128, b.shape, dtype=torch.uint8, generator=g))
    return se


def _local_stack(full, off, n):
    se = V4StackedExperts(n, D, I, swiglu_limit=10.0, layout="halves")
    with torch.no_grad():
        for name in ("w13_packed", "w2_packed", "w13_scale", "w2_scale"):
            getattr(se, name).copy_(getattr(full, name)[off:off + n])
    return se


def _layer(rank, world, experts, fi_local):
    loc = E // world
    obj = types.SimpleNamespace(dim=D, n_routed_experts=E, n_routed_local=loc,
                                ep_expert_offset=rank * loc, experts_stacked=experts,
                                _ep_pad_rows=ROWS)
    obj._deepep_fi_local = lambda device: fi_local
    obj._forward_a2a_bf16 = types.MethodType(V4MoE._forward_a2a_bf16, obj)
    return obj


def _routing(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(n, D, generator=g) * 0.5).to(torch.bfloat16)
    w, ids = torch.rand(n, E, generator=g).topk(K, dim=-1)
    return x, ids.to(torch.int32), (w / w.sum(-1, keepdim=True)).float()


def _run(layers, a2as, data):
    world = len(layers)
    out, errors = [None] * world, [None] * world

    def run(r):
        try:
            x, ids, w = data[r]
            with torch.no_grad():
                out[r] = V4MoE._forward_a2a(layers[r], a2as[r], x, ids, w)
        except Exception as exc:  # noqa: BLE001 -- surfaced by the assertion below
            errors[r] = exc
            a2as[r].group.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    return out, errors


class BF16RouteTest(unittest.TestCase):
    """sm_120 (and Hopper): `_deepep_fi_local` is False, the halves layout."""

    def _check(self, world, counts, data=None):
        full = _full_stack()
        loc = E // world
        group = _FakeGroup(world)
        a2as = [_FakeA2A(group, r, E) for r in range(world)]
        layers = [_layer(r, world, _local_stack(full, r * loc, loc), False) for r in range(world)]
        data = data or [_routing(n, 100 + r) for r, n in enumerate(counts)]
        out, errors = _run(layers, a2as, data)
        self.assertEqual([None] * world, errors)
        for r, ((x, ids, w), y) in enumerate(zip(data, out)):
            with self.subTest(rank=r, n=x.shape[0]):
                # BF16 travels: hidden states, ids, weights; the ids are payload 1
                self.assertEqual([torch.bfloat16, torch.int32, torch.float32],
                                 [p.dtype for p in a2as[r].payloads])
                self.assertEqual((x.shape[0], D), tuple(y.shape))
                self.assertEqual(torch.float32, y.dtype)
                self.assertTrue(bool(torch.isfinite(y).all()), "a stale row reached the output")
                self.assertEqual("idle", a2as[r]._state.phase)
                if x.shape[0]:
                    # the one-GPU path: every expert in one stack, the same forward
                    want = full(x, ids, w)
                    rel = ((y - want).norm() / want.norm()).item()
                    # two BF16 roundings (each rank's share, the combine), 2^-9 each
                    self.assertLess(rel, 4e-3, f"rank {r}: rel {rel:.2e}")

    def test_two_ranks_uneven(self):
        self._check(2, [5, 2])

    def test_one_rank_sends_nothing(self):
        self._check(2, [6, 0])

    def test_four_ranks_at_the_bound(self):
        self._check(4, [ROWS] * 4)

    def test_hand_written_rows(self):
        """Two rows written by hand, so the cases do not depend on a seeded top-k: on rank 0,
        token 0's experts are split over both ranks (0 and 1 on rank 0, 5 on rank 1), and
        token 1's experts all live on the other rank (5, 6, 7)."""
        ids0 = torch.tensor([[0, 1, 5], [5, 6, 7]], dtype=torch.int32)
        w0 = torch.tensor([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
        x0 = (torch.randn(2, D, generator=torch.Generator().manual_seed(3)) * 0.5).bfloat16()
        loc = E // 2
        split = ((ids0 < loc).any(1) & (ids0 >= loc).any(1)).tolist()
        other = (ids0 >= loc).all(1).tolist()
        self.assertEqual([True, False], split, "token 0 must be split over both ranks")
        self.assertEqual([False, True], other, "token 1 must live on the other rank only")
        self._check(2, [2, 3], data=[(x0, ids0, w0), _routing(3, 7)])

    def test_one_rank_local_ids_only(self):
        """Each rank's stack sees LOCAL ids (``local == global - offset``) for its own slots,
        and the sentinel ``n_routed_local`` at weight 0 for every other slot, one source
        rank's slab at a time."""
        full = _full_stack()
        group = _FakeGroup(2)
        a2as = [_FakeA2A(group, r, E) for r in range(2)]
        seen = [[], []]

        def spy(stack, r):
            def call(x, ids, w):
                seen[r].append((ids.clone(), w.clone(), int(x.shape[0])))
                return V4StackedExperts.forward(stack, x, ids, w)
            return call

        layers = []
        for r in range(2):
            st = _local_stack(full, r * 4, 4)
            layers.append(_layer(r, 2, spy(st, r), False))
        out, errors = _run(layers, a2as, [_routing(5, 1), _routing(3, 2)])
        self.assertEqual([None, None], errors)
        for r in range(2):
            # one call per source rank's slab of ROWS rows, so the forward's fp32 intermediates
            # are those of ROWS tokens, not of world x ROWS
            self.assertEqual([ROWS, ROWS], [rows for _, _, rows in seen[r]])
            off, gids = r * 4, a2as[r].recv[1]                 # [world, ROWS, K] GLOBAL ids
            for s_rank, (ids, w, _) in enumerate(seen[r]):
                g = gids[s_rank]
                own = (g >= off) & (g < off + 4)
                self.assertTrue(bool(own.any()), f"rank {r} slab {s_rank}: no own slot")
                self.assertTrue(bool((~own).any()), f"rank {r} slab {s_rank}: no other slot")
                self.assertTrue(torch.equal(ids[own], g[own] - off))
                self.assertTrue(bool((ids[~own] == 4).all()), "the sentinel is n_routed_local")
                self.assertTrue(bool((w[~own] == 0).all()))


class FusedLayoutRouteTest(unittest.TestCase):
    """B200/B300: `_deepep_fi_local` is True. The MXFP8 path is the one it was:
    `forward_fi_local` with GLOBAL ids, FP8 rows and their scale bytes."""

    def test_fi_local_keeps_its_path(self):
        calls = []

        class _Experts:
            def __call__(self, *a, **kw):
                raise AssertionError("the stacked forward must not run on the fused layouts")

            def forward_fi_local(self, xq, xsf, gids, w, num_experts, offset, out):
                calls.append((xq.dtype, xsf.dtype, gids.clone(), num_experts, offset))
                out.zero_()
                return out

        def mxfp8_quantize(x, is_sf_swizzled_layout, alignment):
            return (x.to(torch.float8_e4m3fn),
                    torch.full((x.shape[0] * x.shape[1] // 32,), 127, dtype=torch.uint8))

        fi = types.ModuleType("flashinfer")
        fi.mxfp8_quantize = mxfp8_quantize
        from tnd import flashinfer_toolchain as ft
        group = _FakeGroup(2)
        a2as = [_FakeA2A(group, r, E) for r in range(2)]
        layers = [_layer(r, 2, _Experts(), True) for r in range(2)]
        with mock.patch.dict(sys.modules, {"flashinfer": fi}), \
                mock.patch.object(ft, "mxfp8_quantize_usable", return_value=(True, "stub")):
            out, errors = _run(layers, a2as, [_routing(4, 1), _routing(3, 2)])
        self.assertEqual([None, None], errors)
        self.assertEqual(2, len(calls))
        for xq_dtype, xsf_dtype, gids, num_experts, offset in calls:
            self.assertEqual((torch.float8_e4m3fn, torch.uint8), (xq_dtype, xsf_dtype))
            self.assertEqual(E, num_experts)
            self.assertTrue(bool(((gids == -1) | ((gids >= 0) & (gids < E))).all()))
        self.assertEqual({0, 4}, {c[4] for c in calls})
        for r in range(2):
            self.assertEqual([torch.float8_e4m3fn, torch.uint8, torch.int32, torch.float32],
                             [p.dtype for p in a2as[r].payloads])


def _gpu(cap):
    return mock.patch.multiple(torch.cuda, is_available=mock.Mock(return_value=True),
                               get_device_capability=mock.Mock(return_value=cap),
                               current_device=mock.Mock(return_value=0),
                               is_current_stream_capturing=mock.Mock(return_value=False))


class ArmDecisionTest(unittest.TestCase):
    """`expert_arm` per GPU and layout; the refused arm's error; the kept decision."""

    def _stack(self, layout):
        return types.SimpleNamespace(trtllm_layout=layout == "trtllm",
                                     w13_interleave64=layout == "interleave64")

    def test_arm_per_gpu_and_layout(self):
        from tnd import flashinfer_toolchain as ft
        from tnd.models.deepseek_v4_moe import expert_arm
        dev = torch.device("cuda", 0)
        cases = [((10, 0), "interleave64", (True, "ok"), "mxfp8"),
                 ((10, 3), "trtllm", (True, "ok"), "mxfp8"),
                 ((10, 0), "interleave64", (False, "no image"), "refused"),
                 ((10, 0), "halves", (False, "no image"), "bf16"),   # the halves layout on B200: a fix
                 ((12, 0), "interleave64", (True, "ok"), "bf16"),
                 ((12, 0), "halves", (True, "ok"), "bf16"),
                 ((9, 0), "halves", (True, "ok"), "bf16")]
        for cap, layout, probe, want in cases:
            with self.subTest(cap=cap, layout=layout, probe=probe), _gpu(cap), \
                    mock.patch.object(ft, "mxfp8_quantize_usable", return_value=probe):
                self.assertEqual(want, expert_arm(self._stack(layout), dev)[0])

    def test_refused_arm_raises_the_probe_reason(self):
        layer = _layer(0, 2, None, False)
        layer._a2a_arm_cached = ("refused", "no kernel image for sm_100")
        with self.assertRaisesRegex(RuntimeError, "mxfp8_quantize.*no kernel image for sm_100"):
            V4MoE._forward_a2a_bf16(layer, None, torch.zeros(1, D), torch.zeros(1, K, dtype=torch.int32),
                                    torch.ones(1, K))

    def test_kept_decision_is_never_overwritten(self):
        """Decided at attach, kept; a call inside a capture reads it and never runs the probe
        (whose capture-time answer is "not decided"). With nothing kept, a call inside a
        capture raises instead of keeping that answer."""
        from tnd import flashinfer_toolchain as ft
        dev = torch.device("cuda", 0)
        moe = types.SimpleNamespace(experts_stacked=self._stack("interleave64"))
        probe = mock.Mock(return_value=(False, "a CUDA graph is capturing; not decided"))
        with _gpu((10, 0)), mock.patch.object(ft, "mxfp8_quantize_usable", probe), \
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            V4MoE._set_a2a_arm(moe, "mxfp8")
            for _ in range(3):
                self.assertTrue(V4MoE._deepep_fi_local(moe, dev))
            self.assertEqual(("mxfp8", ""), moe._a2a_arm_cached)
            probe.assert_not_called()
            fresh = types.SimpleNamespace(experts_stacked=self._stack("interleave64"))
            with self.assertRaisesRegex(RuntimeError, "before a CUDA-graph capture"):
                V4MoE._deepep_fi_local(fresh, dev)
            self.assertFalse(hasattr(fresh, "_a2a_arm_cached"))


class ArmAgreementTest(unittest.TestCase):
    """`tnd._ep_runner.agree_a2a_arm` on two simulated ranks: different arms stop both
    ranks, naming both values; equal arms are kept on every layer."""

    def _layers(self, arm, n=3):
        out = []
        for _ in range(n):
            m = types.SimpleNamespace(gate=types.SimpleNamespace(weight=torch.zeros(1)))
            m._decide_a2a_arm = lambda device, a=arm: (a, "")
            m._set_a2a_arm = types.MethodType(V4MoE._set_a2a_arm, m)
            out.append(m)
        return out

    def _run_two(self, arms):
        from tnd._ep_runner import agree_a2a_arm
        barrier = threading.Barrier(2)
        sent = [None, None]
        layers = [self._layers(a) for a in arms]
        res, errs = [None, None], [None, None]

        def exchange_for(r):
            def exchange(t):
                sent[r] = t.clone()
                barrier.wait()
                rows = torch.stack(sent)
                barrier.wait()
                return rows
            return exchange

        def run(r):
            try:
                res[r] = agree_a2a_arm(layers[r], exchange_for(r))
            except Exception as exc:  # noqa: BLE001 -- surfaced by the assertions
                errs[r] = exc

        threads = [threading.Thread(target=run, args=(r,)) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        return layers, res, errs

    def test_different_arms_stop_both_ranks(self):
        _, _, errs = self._run_two(["mxfp8", "bf16"])
        for e in errs:
            self.assertIsInstance(e, RuntimeError)
            self.assertIn("rank 0: 1", str(e))
            self.assertIn("rank 1: 0", str(e))

    def test_equal_arms_are_kept_on_every_layer(self):
        layers, res, errs = self._run_two(["bf16", "bf16"])
        self.assertEqual([None, None], errs)
        self.assertEqual(["bf16", "bf16"], res)
        for rank in layers:
            for m in rank:
                self.assertEqual(("bf16", ""), m._a2a_arm_cached)

    def test_refused_on_every_rank_stops_both(self):
        _, _, errs = self._run_two(["refused", "refused"])
        for e in errs:
            self.assertRegex(str(e), "mxfp8_quantize")


if __name__ == "__main__":
    unittest.main()
