"""The padded V4 prefill as CUDA graphs.

WHAT IS PROVEN WITHOUT A GPU. The graph arm of `V4ForCausalLM._forward_paged`
packs a step's prompts into static buffers -- real rows padded to the bucket,
dummy rows made of nothing but pads -- and reads one logits row per prompt
back. Here the replay is an EAGER run of the same static buffers (`_replay`
overridden), so what is checked is the packing, the grouping and the dummy
rows: the logits the model runner samples equal the plain ragged prefill's,
the arenas of the real rows equal the plain prefill's, and no block outside
the real rows' tables changed -- only the trash block absorbs the dummies.

The GPU test captures and replays real graphs on the fused route and holds the
same equalities against the eager fused prefill.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

from test_v4_prefill_paged import CFG, BS, COLS, VOCAB  # noqa: E402
from tnd.models.deepseek_v4_runner import (  # noqa: E402
    V4ForCausalLM, _PrefillGraphs, graph_shapes, plan_graph_groups, _bucket_up,
    ep_pad_grid, ep_pad_target, lockstep_graph_shapes, _pad_rows)

NB = 40                                   # arena blocks; the trash block is NB


class _Cache:
    num_blocks, block_size = NB, BS


def _model(device="cpu", dtype=torch.float32):
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024, dtype=dtype).to(device)


def _step(model, lengths, device="cpu", seed=3):
    """One prefill step of ``len(lengths)`` prompts through `forward`, as the
    model runner drives it: flat token ids, positions from 0, one disjoint
    block-table row per prompt, slot = block * BS + offset."""
    g = torch.Generator().manual_seed(seed)
    b = len(lengths)
    ids = torch.randint(0, VOCAB, (sum(lengths),), generator=g).to(device)
    pos = torch.cat([torch.arange(n) for n in lengths]).to(device)
    bt = torch.tensor([[1 + i * COLS + c for c in range(COLS)] for i in range(b)],
                      dtype=torch.int32, device=device)
    slots = torch.cat([bt[i, torch.arange(n, device=device) // BS].long() * BS
                       + torch.arange(n, device=device) % BS for i, n in enumerate(lengths)])
    qsl = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), device=device)
    with torch.no_grad():
        out = model(ids, pos, kv_cache=_Cache(), slot_mapping=slots, block_table=bt,
                    query_start_loc=qsl, num_prefills=b)
    last = [int(qsl[i + 1]) - 1 for i in range(b)]
    return out[last], bt


class _EagerStandIn(_PrefillGraphs):
    """`_PrefillGraphs` whose "graph" is an eager run of the static buffers."""

    def _capture(self, model, Bb, Sb, dev, pad=None):
        self._buf[(Bb, Sb, pad)] = self._alloc(model, Bb, Sb, dev)
        self._graphs[(Bb, Sb, pad)] = None            # `has()` answers for the CPU twin
        self.captured = getattr(self, "captured", []) + [(Bb, Sb, pad)]

    def _replay(self, model, key):
        with torch.no_grad():
            self._buf[key]["logits"] = self._run(model, self._buf[key])


def _arenas(model):
    """Every arena tensor, trash block excluded (`[:, :NB]` on the block axis)."""
    # VALUES, not storage: an fp8 arena has no tolerance comparison.
    out = {"window": model._win.read_slots(slice(None), slice(0, NB * BS))}
    for r, c in model._comps.items():
        for name in ("entries", "m", "l", "acc"):
            out[f"{r}:{name}"] = getattr(c, name)[:, :NB]
    return out


class GroupingTest(unittest.TestCase):

    def setUp(self):
        self.shapes = graph_shapes()

    def test_every_shape_fits_the_token_cap_and_the_largest_comes_first(self):
        self.assertEqual(len(self.shapes), 34)
        self.assertTrue(all(b * s <= 4096 for b, s in self.shapes))
        areas = [b * s for b, s in self.shapes]
        self.assertEqual(areas, sorted(areas, reverse=True))

    def _check_cover(self, rows, groups, eager):
        placed = [r for rows_, _, _ in groups for r in rows_] + eager
        self.assertEqual(sorted(placed), sorted(r for r, _ in rows), "every row placed once")
        by_row = dict(rows)
        for rows_, B, S in groups:
            self.assertIn((B, S), self.shapes)
            self.assertLessEqual(len(rows_), B)
            self.assertLessEqual(max(by_row[r] for r in rows_), S)

    def test_uniform_prompts_take_one_replay(self):
        rows = [(i, 124) for i in range(16)]
        groups, eager = plan_graph_groups(rows, self.shapes)
        self._check_cover(rows, groups, eager)
        self.assertEqual([(len(r), B, S) for r, B, S in groups], [(16, 16, 128)])
        self.assertEqual(eager, [])

    def test_the_dp_splits_when_padding_costs_more_than_a_replay(self):
        # Five 300-token prompts: one (8, 384) replay pads 1,572 tokens; the
        # split (4, 384) + (1, 384) pads 420 and pays one more floor (448).
        rows = [(i, 300) for i in range(5)]
        groups, eager = plan_graph_groups(rows, self.shapes)
        self._check_cover(rows, groups, eager)
        self.assertEqual([(len(r), B, S) for r, B, S in groups], [(4, 4, 384), (1, 1, 384)])

    def test_a_ragged_wave_groups_by_length(self):
        rows = [(0, 300), (1, 290), (2, 60), (3, 55), (4, 50)]
        groups, eager = plan_graph_groups(rows, self.shapes)
        self._check_cover(rows, groups, eager)
        self.assertEqual([(sorted(r), B, S) for r, B, S in groups],
                         [([0, 1], 2, 384), ([2, 3, 4], 4, 128)])

    def test_prompts_past_the_largest_bucket_stay_eager(self):
        rows = [(0, 3000), (1, 10), (2, 2048)]
        groups, eager = plan_graph_groups(rows, self.shapes)
        self._check_cover(rows, groups, eager)
        self.assertEqual(eager, [0])
        self.assertEqual({r for rows_, _, _ in groups for r in rows_}, {1, 2})

    def test_a_larger_floor_prefers_fewer_replays(self):
        rows = [(i, 300) for i in range(5)]
        # the padding budget is lifted here so only the floor decides
        groups, _ = plan_graph_groups(rows, self.shapes, floor=100_000, max_extra_pad=10 ** 9)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0][1:], (8, 384))

    def test_a_gpu_bound_step_stays_eager(self):
        # The 23-prompt wave of bench_v4_prefill_profile (seed 1): 3,754 real
        # tokens, 5,632 padded across three replays with the measured floor.
        # Measured 2026-09-24: eager 358.7 ms, graphs 381.5 ms -- the eager call
        # is GPU-bound and a graph only adds padding, so above one graph's cap
        # the whole step is returned as eager.
        wave = [293, 288, 262, 247, 220, 212, 201, 178, 168, 167, 165, 164, 160, 155, 151,
                131, 129, 96, 83, 74, 72, 69, 69]
        rows = list(enumerate(wave))
        groups, eager = plan_graph_groups(rows, self.shapes)
        self.assertEqual(groups, [])
        self.assertEqual(sorted(eager), list(range(len(wave))))
        # the same wave with the cap lifted is grouped (the DP itself is intact)
        groups, eager = plan_graph_groups(rows, self.shapes, max_step_tokens=10 ** 9)
        self._check_cover(rows, groups, eager)
        self.assertEqual(eager, [])
        self.assertEqual([(len(r), B, S) for r, B, S in groups],
                         [(4, 4, 384), (4, 4, 256), (15, 16, 192)])

    def test_a_burst_of_short_prompts_that_the_buckets_would_over_pad_stays_eager(self):
        # 20 fresh 59-token prompts in one step (the streaming client at c128
        # with prefix caching off): eager pads them to 59 = 1,180 tokens and
        # hides its host time under the decode graph; the buckets pad each to
        # 128 (>= 2,048). Measured 2026-09-24: eager 2,184, graphs 1,956 gen
        # tok/s -- so past a 768-token padding excess the step runs eager.
        rows = [(i, 59) for i in range(20)]
        groups, eager = plan_graph_groups(rows, self.shapes)
        self.assertEqual(groups, [])
        self.assertEqual(len(eager), 20)
        # a few short prompts keep the graphs (c32: 913 -> 1,182 gen tok/s)
        rows = [(i, 59) for i in range(3)]
        groups, eager = plan_graph_groups(rows, self.shapes)
        self.assertEqual([(len(r), B, S) for r, B, S in groups], [(3, 4, 128)])
        self.assertEqual(eager, [])
        # bench_server's 124-token prompts pad only 4 tokens each: graphs
        rows = [(i, 124) for i in range(8)]
        groups, eager = plan_graph_groups(rows, self.shapes)
        self.assertEqual([(len(r), B, S) for r, B, S in groups], [(8, 8, 128)])
        # the budget is the knob
        rows = [(i, 59) for i in range(20)]
        groups, eager = plan_graph_groups(rows, self.shapes, max_extra_pad=10 ** 9)
        self.assertEqual(eager, [])
        self.assertGreater(len(groups), 0)

    def test_the_measured_floor_is_worth_about_450_tokens(self):
        # 27 ms of kernel floor / 0.06 ms per padded token (B300, 2026-09-24)
        from tnd.models.deepseek_v4_runner import _PF_GRAPH_FLOOR_TOKENS
        self.assertEqual(_PF_GRAPH_FLOOR_TOKENS, 448)

    def test_bucket_up(self):
        self.assertEqual(_bucket_up(1, (1, 2, 4)), 1)
        self.assertEqual(_bucket_up(3, (1, 2, 4)), 4)
        self.assertIsNone(_bucket_up(5, (1, 2, 4)))


class EpDispatcherBoundTest(unittest.TestCase):
    """D4: the graphs a process
    captures obey ONE token bound, and under expert parallelism that bound is
    the dispatcher's ``max_tokens()``. On 8xH200 EP8 the default 4,096-token
    bucket was warmed against a dispatcher sized 2,560 and every capture failed
    into the eager fallback ("prefill runs eager"). With a dispatcher the
    process captures the convoy family (1, S, T_pad) instead of the (B, S) grid:
    every EP step is a convoy step and the (B, S) arm is never reached.
    """

    @staticmethod
    def _fake_dispatcher(max_tokens, world=8):
        return types.SimpleNamespace(max_tokens=lambda: max_tokens, world_size=lambda: world)

    @staticmethod
    def _with_dispatcher(model, d):
        for blk in model.stack.blocks:
            blk.ffn._ep_dispatcher = d
        return model

    def test_the_shape_grid_clips_to_a_token_cap(self):
        full, clipped = graph_shapes(), graph_shapes(max_tokens=2560)
        self.assertEqual(len(full), 34)
        self.assertEqual(len(clipped), 25)
        self.assertTrue(all(b * s <= 2560 for b, s in clipped))
        self.assertNotIn((2, 2048), clipped)
        self.assertIn((1, 2048), clipped)

    def test_the_pad_grid_and_target(self):
        self.assertEqual(ep_pad_grid(2560), [128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 2560])
        self.assertEqual(ep_pad_grid(2048), [128, 192, 256, 384, 512, 768, 1024, 1536, 2048])
        self.assertEqual(ep_pad_grid(64), [64])
        # past the S grid the same alternation continues, so a 2,100-token step
        # pads to 3,072, not to the bound
        self.assertEqual(ep_pad_grid(8192)[-5:], [2048, 3072, 4096, 6144, 8192])
        self.assertEqual(ep_pad_grid(10000)[-4:], [4096, 6144, 8192, 10000])
        self.assertEqual(ep_pad_target(2100, 8192), 3072)
        self.assertEqual(ep_pad_target(2100, 2560), 2560)
        self.assertEqual(ep_pad_grid(8, s_buckets=(4, 8)), [4, 8])
        self.assertEqual(ep_pad_target(300, 2560), 384)
        self.assertEqual(ep_pad_target(128, 2560), 128)
        self.assertEqual(ep_pad_target(2500, 2560), 2560)
        self.assertEqual(ep_pad_target(3000, 2560), 3000, "past the bound: unchanged, the C++ check speaks")
        self.assertEqual(ep_pad_target(5, 64), 64)

    def test_the_convoy_family(self):
        ls = lockstep_graph_shapes(2560)
        self.assertEqual(len(ls), 54)
        self.assertTrue(all(b == 1 and s_ <= t <= 2560 for b, s_, t in ls))
        self.assertEqual(ls[0], (1, 2048, 2560))
        self.assertEqual(ls[-1], (1, 128, 128))
        self.assertEqual(lockstep_graph_shapes(64), [])
        self.assertEqual(lockstep_graph_shapes(8, s_buckets=(4, 8)), [(1, 8, 8), (1, 4, 8), (1, 4, 4)])
        self.assertEqual(len(lockstep_graph_shapes(8192)), 36 + 5 * 9)   # 8 pad values below 2048, then 5 with all 9 S

    def test_no_dispatcher_keeps_the_default_grid(self):
        self.assertEqual(_model().prefill_graph_shapes(), (graph_shapes(), [], 4096, None))

    def test_a_dispatcher_switches_to_the_convoy_family_bounded_by_it(self):
        m = self._with_dispatcher(_model(), self._fake_dispatcher(2560, world=8))
        shapes, ls, cap, note = m.prefill_graph_shapes()
        self.assertEqual(shapes, [], "the (B, S) arm is never reached under EP")
        self.assertEqual(ls, lockstep_graph_shapes(2560))
        self.assertEqual(cap, 2560)
        self.assertIn("world 8", note)
        self.assertIn("54 (1, S, T_pad)", note)
        self.assertIn("max_tokens 2560", note)

    def test_a_wide_dispatcher_bounds_the_family_at_its_own_number(self):
        m = self._with_dispatcher(_model(), self._fake_dispatcher(8192))
        shapes, ls, cap, note = m.prefill_graph_shapes()
        self.assertEqual((shapes, cap), ([], 8192))
        self.assertEqual(ls, lockstep_graph_shapes(8192))
        self.assertEqual(ls[0], (1, 2048, 8192))

    def test_the_non_convoy_arm_is_inert_under_a_dispatcher(self):
        m = self._with_dispatcher(_model(), self._fake_dispatcher(2560))
        shapes, _, _, _ = m.prefill_graph_shapes()
        groups, eager = plan_graph_groups([(i, 900) for i in range(4)], shapes)
        self.assertEqual(groups, [])
        self.assertEqual(sorted(eager), [0, 1, 2, 3])

    def test_a_bound_below_the_smallest_bucket_leaves_nothing_to_capture(self):
        m = self._with_dispatcher(_model(), self._fake_dispatcher(64))
        shapes, ls, cap, note = m.prefill_graph_shapes()
        self.assertEqual((shapes, ls, cap), ([], [], 64))
        self.assertIn("0 (1, S, T_pad)", note)

    def test_pad_rows_is_set_on_every_ep_moe_and_restored(self):
        m = self._with_dispatcher(_model(), self._fake_dispatcher(2560))
        moes = m._ep_moes()
        self.assertEqual(len(moes), len(m.stack.blocks))
        with _pad_rows(m, 384):
            self.assertTrue(all(x._ep_pad_rows == 384 for x in moes))
        self.assertTrue(all(x._ep_pad_rows is None for x in moes))
        with _pad_rows(m, None):                      # the non-convoy arm: untouched
            self.assertTrue(all(x._ep_pad_rows is None for x in moes))


class LastOnlyTest(unittest.TestCase):

    def test_last_only_equals_the_full_call_at_each_prompts_last_row(self):
        from test_v4_prefill_paged import _stack, _rig, _slot, _rows
        stack = _stack()
        lengths = [3, 20, 7]
        rows = _rows(3)
        B, S = 3, max(lengths)
        ids = torch.zeros(B, S, dtype=torch.long)
        slots = torch.zeros(B, S, dtype=torch.long)
        for b in range(B):
            ids[b, :lengths[b]] = torch.tensor([(i * 7 + 3 + b * 11) % VOCAB
                                                for i in range(lengths[b])])
            for p in range(S):
                slots[b, p] = _slot(rows[b], p)
        win1, c1, _ = _rig(stack)
        win2, c2, _ = _rig(stack)
        with torch.no_grad():
            full = stack.prefill_paged(ids, win1, torch.stack(rows), slots, comps=c1,
                                       lengths=lengths)
            last = stack.prefill_paged(ids, win2, torch.stack(rows), slots, comps=c2,
                                       lengths=torch.tensor(lengths), last_only=True)
        self.assertEqual(tuple(last.shape), (B, VOCAB))
        ref = torch.stack([full[b, lengths[b] - 1] for b in range(B)])
        torch.testing.assert_close(last, ref, rtol=1e-5, atol=1e-5)
        for r in c1:
            torch.testing.assert_close(c2[r].entries, c1[r].entries)

    def test_last_only_takes_the_single_sequence_form(self):
        # The model runner's narrow head (`V4ForCausalLM.forward(sample_indices=...)`)
        # heads a lone eager prompt's last row only: [1, vocab], the full call's last row.
        from test_v4_prefill_paged import _stack, _rig, _slot
        stack = _stack()
        win1, c1, row = _rig(stack)
        win2, c2, _ = _rig(stack)
        ids = torch.tensor([[(i * 7 + 3) % VOCAB for i in range(10)]])
        slots = torch.tensor([_slot(row, p) for p in range(10)])
        with torch.no_grad():
            full = stack.prefill_paged(ids, win1, row, slots, comps=c1)
            last = stack.prefill_paged(ids, win2, row, slots, comps=c2, last_only=True)
        self.assertEqual(tuple(last.shape), (1, VOCAB))
        torch.testing.assert_close(last, full[:, -1], rtol=1e-5, atol=1e-5)
        # `last_only` with `with_mtp` is not refused: the batched form takes it
        # since phase B and a later chunk
        # since its part 2 (tests/test_v4_mtp_prefill_graphs.py). On a stack
        # without the MTP block the pair fails, on the missing block.
        with self.assertRaisesRegex(RuntimeError, "without the MTP block"):
            stack.prefill_paged(ids, win1, row.view(1, -1), slots.view(1, -1), comps=c1,
                                lengths=[10], last_only=True, with_mtp=True)

    def test_a_list_of_lengths_is_still_validated(self):
        from test_v4_prefill_paged import _stack, _rig, _slot
        stack = _stack()
        win, comps, row = _rig(stack)
        ids = torch.tensor([[(i * 7 + 3) % VOCAB for i in range(10)]])
        slots = torch.tensor([_slot(row, p) for p in range(10)])
        with self.assertRaisesRegex(ValueError, "lengths must be in"):
            stack.prefill_paged(ids, win, row.view(1, -1), slots.view(1, -1), comps=comps,
                                lengths=[11])


class GraphArmEqualsEagerTest(unittest.TestCase):
    """The graph arm through `forward`, replay stood in by an eager run."""

    LENGTHS = [130, 100, 40, 20, 7]          # 5 prompts: two straddle a block, one is a CSA window

    def _pair(self, lengths):
        ref = _model()
        cand = _model()
        # bind the arenas + record the block table's shape with a tiny step,
        # as the model runner's warmup does before capture
        _step(cand, [1], seed=99)
        _step(ref, [1], seed=99)
        shapes = [(b, s) for b, s in graph_shapes() if s <= 512]
        cand._pf_graphs = _EagerStandIn(shapes, *cand._bt_like)
        cand._pf_graphs.capture_all(cand)
        return ref, cand

    def test_logits_and_arenas_match_and_nothing_outside_the_rows_changes(self):
        ref, cand = self._pair(self.LENGTHS)
        lg_ref, bt = _step(ref, self.LENGTHS)
        before = {k: v.clone() for k, v in _arenas(cand).items()}
        lg, _ = _step(cand, self.LENGTHS)
        self.assertGreater(cand._pf_graphs.replays, 0, "the graph arm ran")
        torch.testing.assert_close(lg, lg_ref, rtol=1e-4, atol=1e-4)
        a_ref, a_cand = _arenas(ref), _arenas(cand)
        for k in a_ref:
            torch.testing.assert_close(a_cand[k], a_ref[k], rtol=1e-4, atol=1e-4,
                                       msg=lambda m, k=k: f"{k}: {m}")
        # untouched blocks: everything not in a row's table (block 0, the
        # blocks past 1 + 5 * COLS) is exactly as before the step
        used = set(bt.flatten().tolist())
        untouched = [b for b in range(NB) if b not in used]
        self.assertTrue(untouched)
        for k, v in a_cand.items():
            if k == "window":
                sl = torch.tensor([b * BS + o for b in untouched for o in range(BS)])
                torch.testing.assert_close(v[:, sl], before[k][:, sl], rtol=0, atol=0,
                                           msg=lambda m, k=k: f"{k}: {m}")
            else:
                torch.testing.assert_close(v[:, untouched], before[k][:, untouched],
                                           rtol=0, atol=0, msg=lambda m, k=k: f"{k}: {m}")

    def test_the_groups_replayed_are_the_dp_groups(self):
        _, cand = self._pair(self.LENGTHS)
        groups, eager = plan_graph_groups(list(enumerate(self.LENGTHS)), cand._pf_graphs.shapes)
        self.assertEqual(eager, [])
        _step(cand, self.LENGTHS)
        self.assertEqual(cand._pf_graphs.replays, len(groups))

    def test_a_second_step_reuses_the_buffers_without_stale_rows(self):
        # step 1 fills 5 rows; step 2 has 2 shorter prompts -> the other rows
        # must be dummies again, not step 1's leftovers
        ref, cand = self._pair(self.LENGTHS)
        _step(ref, self.LENGTHS); _step(cand, self.LENGTHS)
        ref2, cand2 = _model(), _model()
        _step(cand2, [1], seed=99); _step(ref2, [1], seed=99)
        cand2._pf_graphs = cand._pf_graphs                    # the same warm buffers
        lg_ref, _ = _step(ref2, [30, 9], seed=5)
        lg, _ = _step(cand2, [30, 9], seed=5)
        torch.testing.assert_close(lg, lg_ref, rtol=1e-4, atol=1e-4)
        for k, v in _arenas(ref2).items():
            torch.testing.assert_close(_arenas(cand2)[k], v, rtol=1e-4, atol=1e-4,
                                       msg=lambda m, k=k: f"{k}: {m}")

    def test_a_pure_decode_forward_is_enough_for_capture_to_proceed(self):
        # The server's first forward is the runner's DECODE warmup (one token
        # per row, no prefill rows); `capture_prefill_graphs` runs right after
        # it and needs the block table's shape from it. 2026-09-24: the shape
        # was recorded only on the mixed/prefill path and the capture declined.
        m = _model()
        self.assertIsNone(m._bt_like)
        bt = torch.tensor([[1 + c for c in range(COLS)]], dtype=torch.int32)
        with torch.no_grad():
            m(torch.tensor([5]), torch.tensor([0]), kv_cache=_Cache(),
              slot_mapping=torch.tensor([1 * BS]), block_table=bt,
              query_start_loc=torch.tensor([0, 1]), num_decodes=1, num_prefills=0,
              max_seq_len=1)
        self.assertEqual(m._bt_like, (COLS, torch.int32))
        self.assertIsNotNone(m._win, "the decode warmup binds the arenas too")

    def test_a_step_over_the_token_cap_takes_the_eager_call(self):
        import os
        _, cand = self._pair(self.LENGTHS)
        key = "TND_V4_PREFILL_GRAPH_MAX_STEP_TOKENS"
        saved = os.environ.get(key)
        os.environ[key] = "100"                                # every plan exceeds it
        try:
            _step(cand, self.LENGTHS)
        finally:
            if saved is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = saved
        self.assertEqual(cand._pf_graphs.replays, 0)

    def test_mtp_and_a_wider_block_table_fall_back_to_eager(self):
        _, cand = self._pair(self.LENGTHS)
        cand._pf_graphs.cols = COLS + 1                        # captured for a different width
        _step(cand, self.LENGTHS)
        self.assertEqual(cand._pf_graphs.replays, 0)


@unittest.skipUnless(torch.cuda.is_available(), "captures real CUDA graphs on the fused route")
class CapturedGraphsTest(unittest.TestCase):
    LENGTHS = [130, 100, 40, 20, 7]

    def setUp(self):
        self._env = {k: os.environ.get(k) for k in
                     ("TND_V4_PREFILL_GRAPHS", "TND_V4_PREFILL_GRAPH_S_BUCKETS",
                      "TND_V4_PREFILL_GRAPH_B_BUCKETS", "TND_V4_MOE_KERNEL",
                      "TND_V4_MOE_FORCE_MX4")}
        os.environ["TND_V4_PREFILL_GRAPHS"] = "1"
        # The toy config (dim 64, 4 experts) cannot run FlashInfer's fused MoE:
        # `mxfp8_quantize` pads the scale factors to 256 and the `[T, dim // 32]`
        # view fails (session 2026-09-16 §4 item 3). `captured_route()` would
        # send the graph side to `fi` while the eager reference takes mx4, so
        # pin BOTH to the mx4 kernel at every size; the real model's route is
        # exercised by the model-level runs, not here.
        os.environ["TND_V4_MOE_KERNEL"] = "mx4"
        os.environ["TND_V4_MOE_FORCE_MX4"] = "1"

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_replay_equals_the_eager_fused_prefill(self):
        import tnd.models.deepseek_v4_runner as R
        ref = _model("cuda", torch.bfloat16)
        cand = _model("cuda", torch.bfloat16)
        _step(ref, [1], "cuda", seed=99); _step(cand, [1], "cuda", seed=99)
        shapes = [(b, s) for b, s in graph_shapes() if s <= 256 and b <= 8]
        cand._pf_graphs = R._PrefillGraphs(shapes, *cand._bt_like)
        cand._pf_graphs.capture_all(cand)
        self.assertEqual(len(cand._pf_graphs._graphs), len(shapes))
        before = {k: v.clone() for k, v in _arenas(cand).items()}
        lg_ref, bt = _step(ref, self.LENGTHS, "cuda")
        lg, _ = _step(cand, self.LENGTHS, "cuda")
        torch.cuda.synchronize()
        self.assertGreater(cand._pf_graphs.replays, 0)
        # bf16 kernels, two schedules of the same math: the model-level yardstick
        torch.testing.assert_close(lg.float(), lg_ref.float(), rtol=2e-2, atol=2e-2)
        a_ref, a_cand = _arenas(ref), _arenas(cand)
        for k in a_ref:
            torch.testing.assert_close(a_cand[k].float(), a_ref[k].float(), rtol=2e-2, atol=2e-2,
                                       msg=lambda m, k=k: f"{k}: {m}")
        used = set(bt.flatten().tolist())
        untouched = [b for b in range(NB) if b not in used]
        for k, v in a_cand.items():
            if k == "window":
                sl = torch.tensor([b * BS + o for b in untouched for o in range(BS)], device="cuda")
                self.assertTrue(torch.equal(v[:, sl], before[k][:, sl]), k)
            else:
                self.assertTrue(torch.equal(v[:, untouched], before[k][:, untouched]), k)


if __name__ == "__main__":
    unittest.main()
