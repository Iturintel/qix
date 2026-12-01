"""FlashMLA sparse prefill for DeepSeek-V4: the CPU half of the evidence.

`kernels/v4_flashmla_prefill` replaces `sparse_attn_2src` on the two prefill
roads with FlashMLA's SM100 kernel, which reads ONE key table. The roads hold
their keys in two (the window and the compressed entries), so the module
gathers a workspace and rebases the two index lists onto it. What is pinned here,
without a GPU:

  * the data mapping: gather + combine, fed to the op's torch twin, computes
    the same attention as `sparse_attn_2src_torch` on the original two tables,
    on CSA, HCA and sliding-window-only layers, with all-`-1` rows exactly zero,
    for a bf16 and an fp8 window arena, and on the fresh-prompt road;
  * the combined list is in the kernel's form: valid ids first, `-1` after,
    `topk_length` counting them, width 128 / 640 / round_up(128 + n_ent, 128);
  * the decision: off by default, off with a reason when the op is missing,
    logged once per outcome, and a run with the flag on but no op is
    bit-identical to a run with the flag off;
  * on the CPU toy V4 (the rig of test_v4_chunk_prefill_road), a chunked prefill
    through both roads with the op replaced by its twin gives the logits the
    Triton road gives;
  * the build: the CMake gate's truth table under real cmake, the gencode strip,
    the op registered only under its define, the vendored tree self-contained,
    the MIT notice in debian/copyright.

The kernel against the Triton road on a Blackwell card is
`tests/test_v4_flashmla_prefill_gpu.py`.
"""
from __future__ import annotations

import ast
import logging
import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels import v4_flashmla_prefill as fm  # noqa: E402
from tnd.kernels.v4_sparse_attn_split import (  # noqa: E402
    _dequant_window_torch, sparse_attn_2src, sparse_attn_2src_torch,
)

REPO = Path(__file__).resolve().parents[1]
FM_DIR = REPO / "csrc" / "attention" / "flashmla_sm100"
VENDOR = FM_DIR / "flashmla"
LOGGER = "tnd.kernels.v4_flashmla_prefill"
FLASHMLA_COMMIT = "0eee43b12f034b657133cf2afca6a72ebb6efccf"


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-30))


# ---------------------------------------------------------------------------
# one chunk's addressing, built the way `V4Attention._chunk_attend` builds it

def _chunk(kind, *, p=300, s=24, W=128, H=8, D=64, ratio=4, topk=32,
           n_slots=1024, n_ent_arena=512, dead_rows=(), seed=0, dtype=torch.float32):
    """Tensors for ``s`` query rows at positions ``p .. p + s - 1``.

    ``kind``: "csa" (window + selected entries), "hca" (window + every visible
    entry), "swa" (window only). Returns a dict with both forms of the lists:
    the arena form `sparse_attn_2src` reads (`idx1` slots, `ent_flat` flat ids)
    and the workspace form (`slot_tab`/`win_ids`, `ent_rows`/`ent_ids`).
    """
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(s, H, D, generator=g).to(dtype)
    win_table = torch.randn(n_slots, D, generator=g).to(dtype)
    n_prev = min(p, W - 1)
    slot_tab = torch.randperm(n_slots, generator=g)[: n_prev + s]
    t = torch.arange(s).view(s, 1)
    jw = torch.arange(W).view(1, W)
    rel_pos = t + jw - (W - 1)
    ok1 = (rel_pos + p) >= 0
    tab_idx = (rel_pos + n_prev).clamp(min=0)
    win_ids = torch.where(ok1, tab_idx, torch.full_like(tab_idx, -1))
    idx1 = torch.where(ok1, slot_tab[tab_idx], torch.full_like(tab_idx, -1))
    out = dict(q=q, win_table=win_table, slot_tab=slot_tab, win_ids=win_ids,
               idx1=idx1, ent_table=None, ent_rows=None, ent_ids=None,
               ent_flat=None, sink=torch.randn(H, generator=g), scale=D ** -0.5)
    if kind != "swa":
        n_ent = (p + s) // ratio
        n_ent_arena = max(n_ent_arena, 2 * n_ent)      # other sequences' entries too
        ent_table = torch.randn(n_ent_arena, D, generator=g).to(dtype)
        ent_rows = torch.randperm(n_ent_arena, generator=g)[:n_ent]
        js = torch.arange(n_ent)
        vis = js.view(1, -1) < ((torch.arange(s) + p + 1) // ratio).view(s, 1)
        if kind == "hca":
            ent_ids = torch.where(vis, js.view(1, -1).expand(s, -1),
                                  torch.full((s, n_ent), -1, dtype=torch.long))
        else:
            # a selection: `topk` visible entries per row, some slots unused
            scores = torch.rand(s, n_ent, generator=g).masked_fill(~vis, -1.0)
            top = scores.topk(min(topk, n_ent), dim=1)
            ent_ids = torch.where(top.values >= 0, top.indices,
                                  torch.full_like(top.indices, -1))
        ent_flat = torch.where(ent_ids >= 0, ent_rows[ent_ids.clamp(min=0)],
                               torch.full_like(ent_ids, -1))
        out.update(ent_table=ent_table, ent_rows=ent_rows, ent_ids=ent_ids,
                   ent_flat=ent_flat)
    for r in dead_rows:
        out["win_ids"][r] = -1
        out["idx1"][r] = -1
        if out["ent_ids"] is not None:
            out["ent_ids"][r] = -1
            out["ent_flat"][r] = -1
    return out


def _flashmla_form(c):
    """gather + combine + the op's twin, as `attend_arenas` composes them."""
    ws = fm.gather_workspace_torch(c["win_table"], c["slot_tab"], c["ent_table"],
                                   c["ent_rows"], dtype=c["q"].dtype)
    idx, n = fm.combine_indices_torch(c["win_ids"], c["ent_ids"], c["slot_tab"].shape[0])
    return fm.sparse_prefill_torch(c["q"], ws, idx, n, c["sink"], c["scale"]), idx, n


def _triton_form(c):
    """What the chunk road hands `sparse_attn_2src` today."""
    return sparse_attn_2src_torch(c["q"], c["win_table"], c["idx1"], c["ent_table"],
                                  c["ent_flat"], c["sink"], c["scale"])


class DataMappingTest(unittest.TestCase):
    """Gather + combine + the op's function == `sparse_attn_2src` on two tables."""

    def _check(self, kind, **kw):
        c = _chunk(kind, dead_rows=(0, 5), **kw)
        got, idx, n = _flashmla_form(c)
        want = _triton_form(c)
        self.assertLess(rel(got, want), 1e-5, kind)
        for r in (0, 5):
            self.assertTrue(bool((got[r] == 0).all()), f"{kind}: dead row {r} must be 0")
            self.assertTrue(bool((want[r] == 0).all()))
            self.assertEqual(0, int(n[r]))
        return idx, n

    def test_csa_layer(self):
        idx, _ = self._check("csa", ratio=4, topk=512, p=4000, s=16)
        self.assertEqual(640, idx.shape[-1], "128 window + 512 selected")

    def test_hca_layer(self):
        idx, _ = self._check("hca", ratio=128, p=4000, s=16)
        n_ent = (4000 + 16) // 128
        self.assertEqual(-(-(128 + n_ent) // 128) * 128, idx.shape[-1])

    def test_sliding_window_only_layer(self):
        idx, _ = self._check("swa")
        self.assertEqual(128, idx.shape[-1])

    def test_chunk_near_the_start_of_the_sequence(self):
        # p < window: positions before 0 are -1 in the window list
        self._check("csa", p=40, s=24, ratio=4, topk=8)
        self._check("hca", p=40, s=200, ratio=128)

    def test_bf16_tables(self):
        c = _chunk("csa", dtype=torch.bfloat16, ratio=4, topk=64, p=2000)
        got, _, _ = _flashmla_form(c)
        self.assertEqual(torch.bfloat16, got.dtype)
        self.assertLess(rel(got, _triton_form(c)), 1e-2)


class CombineFormTest(unittest.TestCase):
    """The list the kernel reads: compact, -1 tail, a count, a padded width."""

    def test_widths(self):
        self.assertEqual(128, fm.padded_topk(1))
        self.assertEqual(128, fm.padded_topk(128))
        self.assertEqual(256, fm.padded_topk(129))
        self.assertEqual(640, fm.padded_topk(640))
        self.assertEqual(256, fm.padded_topk(128 + 33))

    def test_valid_ids_first_in_order_then_minus_one(self):
        i1 = torch.tensor([[3, -1, 1, -1], [-1, -1, -1, -1], [0, 1, 2, 3]])
        i2 = torch.tensor([[-1, 2, 0], [1, -1, -1], [-1, -1, -1]])
        idx, n = fm.combine_indices_torch(i1, i2, 10)
        self.assertEqual((3, 1, 128), tuple(idx.shape))
        self.assertEqual(torch.int32, idx.dtype)
        self.assertEqual([4, 1, 4], n.tolist())
        self.assertEqual([3, 1, 12, 10], idx[0, 0, :4].tolist())
        self.assertEqual([11], idx[1, 0, :1].tolist())
        self.assertEqual([0, 1, 2, 3], idx[2, 0, :4].tolist())
        for r in range(3):
            self.assertTrue(bool((idx[r, 0, int(n[r]):] == -1).all()))

    def test_random_rows_keep_their_multiset(self):
        g = torch.Generator().manual_seed(3)
        i1 = torch.randint(-1, 50, (40, 128), generator=g)
        i2 = torch.randint(-1, 30, (40, 300), generator=g)
        idx, n = fm.combine_indices_torch(i1, i2, 50)
        self.assertEqual(512, idx.shape[-1])
        for r in range(40):
            want = sorted([int(v) for v in i1[r] if v >= 0]
                          + [int(v) + 50 for v in i2[r] if v >= 0])
            got = idx[r, 0, : int(n[r])].tolist()
            self.assertEqual(want, sorted(got))
            self.assertTrue(all(v >= 0 for v in got))


class FreshRoadTest(unittest.TestCase):
    """`attend_tables`: the prompt's kv + its entries stacked into the workspace."""

    def test_equals_the_two_table_call(self):
        g = torch.Generator().manual_seed(7)
        T, H, D, N1, N2 = 20, 8, 64, 20, 5
        q = torch.randn(T, H, D, generator=g)
        tab1 = torch.randn(N1, D, generator=g)
        tab2 = torch.randn(N2, D, generator=g)
        i1 = torch.randint(-1, N1, (T, 8), generator=g)
        i2 = torch.randint(-1, N2, (T, N2), generator=g)
        i1[3] = -1
        i2[3] = -1
        sink = torch.randn(H, generator=g)
        want = sparse_attn_2src_torch(q, tab1, i1, tab2, i2, sink, D ** -0.5)
        with mock.patch.object(fm, "sparse_prefill", fm.sparse_prefill_torch):
            got = fm.attend_tables(q, tab1, i1, tab2, i2, sink, D ** -0.5)
            got_swa = fm.attend_tables(q, tab1, i1, None, None, sink, D ** -0.5)
        self.assertLess(rel(got, want), 1e-5)
        self.assertTrue(bool((got[3] == 0).all()))
        want_swa = sparse_attn_2src_torch(q, tab1, i1, None, None, sink, D ** -0.5)
        self.assertLess(rel(got_swa, want_swa), 1e-5)


class Fp8WindowTest(unittest.TestCase):
    """An fp8 window arena is dequantised by the gather, exactly as the
    Triton road's tile loop and `read_slots` dequantise it."""

    def setUp(self):
        from tnd.models.deepseek_v4_paged_window import V4PagedWindow
        g = torch.Generator().manual_seed(11)
        self.D, self.RD = 128, 32
        self.win = V4PagedWindow(1, 8, 16, self.D, device="cpu", dtype=torch.bfloat16,
                                 fp8=True, rope_dim=self.RD, scale_block=32)
        self.assertTrue(self.win.fp8)
        slots = torch.arange(8 * 16)
        self.win.write(0, slots, (torch.randn(slots.numel(), self.D, generator=g) * 3)
                       .to(torch.bfloat16))
        self.g = g

    def test_gather_equals_read_slots(self):
        rows = torch.tensor([5, -1, 17, 127, 128 + 1, 0])
        ws = fm.gather_workspace_torch(self.win.pool[0], rows, t1_scale=self.win.scale[0],
                                       t1_rope=self.win.rope[0], t1_scale_block=32)
        ok = (rows >= 0) & (rows < self.win.pool.shape[1])
        want = self.win.read_slots(0, rows.clamp(0, self.win.pool.shape[1] - 1))
        want = want.masked_fill(~ok.unsqueeze(-1), 0)
        self.assertTrue(torch.equal(ws, want.to(ws.dtype)))

    def test_attention_equals_the_fp8_triton_road(self):
        H, s, W = 4, 12, 16
        q = torch.randn(s, H, self.D, generator=self.g).to(torch.bfloat16)
        slot_tab = torch.randperm(128, generator=self.g)[: W - 1 + s]
        t = torch.arange(s).view(s, 1)
        win_ids = t + torch.arange(W).view(1, W)            # rows of slot_tab, all valid
        idx1 = slot_tab[win_ids]
        sink = torch.randn(H, generator=self.g)
        want = sparse_attn_2src(q, self.win.pool[0], idx1, None, None, sink, self.D ** -0.5,
                                t1_scale=self.win.scale[0], t1_rope=self.win.rope[0],
                                t1_rope_dim=self.RD, t1_scale_block=32)
        with mock.patch.object(fm, "sparse_prefill", fm.sparse_prefill_torch):
            got = fm.attend_arenas(q, self.win.pool[0], slot_tab, win_ids, None, None, None,
                                   sink, self.D ** -0.5, win_scale=self.win.scale[0],
                                   win_rope=self.win.rope[0], win_scale_block=32)
        self.assertLess(rel(got, want), 1e-2)


class DecisionTest(unittest.TestCase):
    """On by default; off with a reason when the op is missing; logged once."""

    def setUp(self):
        fm.reset()
        self.addCleanup(fm.reset)
        self.q = torch.zeros(4, 64, 512, dtype=torch.bfloat16)

    def _decisions(self, env, calls=3):
        with mock.patch.dict(os.environ, env, clear=False), \
                self.assertLogs(LOGGER, level="INFO") as logs:
            got = [fm.enabled(self.q) for _ in range(calls)]
        return got, [r.getMessage() for r in logs.records]

    def test_on_by_default_off_with_zero_and_logged_once(self):
        """Requested by default since 2026-10-13 (+10 % c64 prompt tok/s on a
        B300); it still runs only where the op is built (the checks below).
        ``TND_V4_FLASHMLA_PREFILL=0`` turns it off and says so once."""
        env = {k: v for k, v in os.environ.items() if k != fm.ENV_FLAG}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(fm.requested())
        env[fm.ENV_FLAG] = "0"
        with mock.patch.dict(os.environ, env, clear=True), \
                self.assertLogs(LOGGER, level="INFO") as logs:
            got = [fm.enabled(self.q) for _ in range(3)]
        self.assertEqual([False] * 3, got)
        self.assertEqual(["V4 FlashMLA sparse prefill: off "
                          "(TND_V4_FLASHMLA_PREFILL is not 1)"],
                         [r.getMessage() for r in logs.records])

    def test_flag_on_without_the_op_falls_back_and_says_why(self):
        with mock.patch.object(fm, "_op_registered", return_value=False):
            got, msgs = self._decisions({fm.ENV_FLAG: "1"})
        self.assertEqual([False] * 3, got)
        self.assertEqual(1, len(msgs), msgs)
        self.assertIn("off", msgs[0])
        self.assertIn("tnd_paged::flashmla_sparse_prefill is not registered", msgs[0])
        self.assertIn("TND_FLASHMLA_SM100", msgs[0])

    def test_fallback_is_a_warning_only_when_asked_for_explicitly(self):
        """Default on + no op = this machine cannot run it: info. An explicit
        ``=1`` that cannot be honoured is a warning. Neither raises."""
        env = {k: v for k, v in os.environ.items() if k != fm.ENV_FLAG}
        for flag, level in ((None, "INFO"), ("1", "WARNING")):
            fm.reset()
            if flag is not None:
                env[fm.ENV_FLAG] = flag
            with self.subTest(flag=flag), \
                    mock.patch.object(fm, "_op_registered", return_value=False), \
                    mock.patch.dict(os.environ, env, clear=True), \
                    self.assertLogs(LOGGER, level="INFO") as logs:
                self.assertFalse(fm.enabled(self.q))
            self.assertEqual([level], [r.levelname for r in logs.records])

    def test_the_op_is_probed_once(self):
        with mock.patch.object(fm, "_op_registered", return_value=False) as probe, \
                mock.patch.dict(os.environ, {fm.ENV_FLAG: "1"}):
            for _ in range(5):
                fm.decide(self.q)
        self.assertEqual(1, probe.call_count)

    def test_flag_on_with_the_op_but_a_cpu_query(self):
        with mock.patch.object(fm, "_op_registered", return_value=True):
            got, msgs = self._decisions({fm.ENV_FLAG: "1"}, calls=2)
        self.assertEqual([False, False], got)
        self.assertEqual(["V4 FlashMLA sparse prefill: off (the query is not on a CUDA device)"],
                         msgs)

    def test_only_the_value_1_turns_it_on(self):
        for v in ("0", "true", "yes", ""):
            with self.subTest(v=v), mock.patch.dict(os.environ, {fm.ENV_FLAG: v}):
                self.assertFalse(fm.requested())
        with mock.patch.dict(os.environ, {fm.ENV_FLAG: "1"}):
            self.assertTrue(fm.requested())


class HeadPadTest(unittest.TestCase):
    """A tensor-parallel rank holds 64/N heads; the kernel takes 64. The query
    and the sink are zero-padded up and the pad heads' output dropped, so the
    first H heads of the padded call equal the unpadded call (torch twin)."""

    def test_pad_shapes_and_values(self):
        q = torch.randn(5, 32, 512, dtype=torch.bfloat16)
        sink = torch.randn(32)
        qp, sp = fm.pad_heads(q, sink)
        self.assertEqual((5, 64, 512), tuple(qp.shape))
        self.assertEqual((64,), tuple(sp.shape))
        self.assertTrue(torch.equal(q, qp[:, :32]) and torch.equal(sink, sp[:32]))
        self.assertEqual(0.0, float(qp[:, 32:].abs().sum()) + float(sp[32:].abs().sum()))
        q64 = torch.randn(2, 64, 512, dtype=torch.bfloat16)
        self.assertIs(q64, fm.pad_heads(q64, sink.new_zeros(64))[0], "64 heads: as given")
        with self.assertRaisesRegex(ValueError, "at most 64"):
            fm.pad_heads(torch.zeros(1, 65, 512), torch.zeros(65))

    def test_a_step_scratch_zeroes_the_pad_once_and_reuses_the_buffer(self):
        """P6 of plan-2026-10-26: with the step's scratch dict, the second
        layer's call reuses the first's padded buffer (no new zero-fill), the
        held heads carry the new query and the pad heads are still zero."""
        scratch = {}
        q1 = torch.randn(5, 16, 512, dtype=torch.bfloat16)
        q2 = torch.randn(5, 16, 512, dtype=torch.bfloat16)
        sink = torch.randn(16)
        qp1, sp1 = fm.pad_heads(q1, sink, scratch)
        qp2, sp2 = fm.pad_heads(q2, sink * 2, scratch)
        self.assertIs(qp1, qp2, "one buffer per (rows, dim, dtype, device) per step")
        self.assertIs(sp1, sp2)
        self.assertTrue(torch.equal(q2, qp2[:, :16]) and torch.equal(sink * 2, sp2[:16]))
        self.assertEqual(0.0, float(qp2[:, 16:].abs().sum()) + float(sp2[16:].abs().sum()))
        self.assertEqual(2, len(scratch))
        # a different row count is another buffer; no scratch is today's path
        qp3, _ = fm.pad_heads(torch.randn(3, 16, 512, dtype=torch.bfloat16), sink, scratch)
        self.assertIsNot(qp3, qp1)
        self.assertIsNot(fm.pad_heads(q1, sink)[0], qp1)

    def test_a_query_already_in_the_padded_buffer_is_not_copied(self):
        """P6: the attention rotates its query into `padded_query(...)[:, :H]`;
        `pad_heads` recognises that view and hands the buffer back as it is."""
        scratch = {}
        q = torch.randn(5, 16, 512, dtype=torch.bfloat16)
        buf = fm.padded_query(q, scratch)
        self.assertEqual((5, 64, 512), tuple(buf.shape))
        self.assertIs(buf, fm.padded_query(q, scratch))
        view = buf[:, :16]
        view.copy_(q)
        sink = torch.randn(16)
        qp, sp = fm.pad_heads(view, sink, scratch)
        self.assertIs(qp, buf)
        self.assertTrue(torch.equal(q, qp[:, :16]))
        self.assertEqual(0.0, float(qp[:, 16:].abs().sum()))
        # a plain query still copies in
        q2 = torch.randn(5, 16, 512, dtype=torch.bfloat16)
        qp2, _ = fm.pad_heads(q2, sink, scratch)
        self.assertIs(qp2, buf)
        self.assertTrue(torch.equal(q2, qp2[:, :16]))

    def test_padded_twin_matches_the_unpadded_one_on_the_held_heads(self):
        torch.manual_seed(0)
        T, N, W = 4, 40, 128
        q = torch.randn(T, 32, 512)
        kv = torch.randn(N, 512)
        idx = torch.randint(0, N, (T, 1, W), dtype=torch.int32)
        n = torch.tensor([W, 10, 1, 33], dtype=torch.int32)
        sink = torch.randn(32)
        want = fm.sparse_prefill_torch(q, kv, idx, n, sink, 0.1)
        qp, sp = fm.pad_heads(q, sink)
        got = fm.sparse_prefill_torch(qp, kv, idx, n, sp, 0.1)[:, :32]
        torch.testing.assert_close(want, got)

    def test_decide_accepts_fewer_heads_and_names_the_pad(self):
        """The shape rule is the last check; the others are made to pass."""
        with mock.patch.object(fm, "_op_registered", return_value=True), \
                mock.patch.dict(fm._PROBE, {("arch", 0): (True, "sm_100"),
                                            ("flashmla", 0, 32): (True, "probe passed")}), \
                mock.patch.dict(os.environ, {fm.ENV_FLAG: "1"}):
            q = mock.MagicMock()
            q.is_cuda = True
            q.device.index = 0
            q.dtype = torch.bfloat16
            q.dim.return_value = 3
            q.shape = (7, 32, 512)
            on, why = fm.decide(q)
            self.assertTrue(on)
            self.assertIn("32 of 64 heads", why)
            q.shape = (7, 65, 512)
            on, why = fm.decide(q)
            self.assertFalse(on)
            self.assertIn("padded up to 64", why)


# ---------------------------------------------------------------------------
# the call sites, on the CPU toy V4

class CallSiteTest(unittest.TestCase):
    """Both prefill roads through `V4Attention`, on the toy of
    test_v4_chunk_prefill_road (CSA ratio 4 with live selection, HCA ratio 128,
    window 8). `use_split_kernel` is forced on so the roads take the branch the
    GPU takes; on the CPU `sparse_attn_2src` runs its torch twin.

      * flag off               -> the Triton road (the reference logits);
      * flag on, op missing    -> bit-identical to flag off, one "off" line;
      * flag on, op = its twin -> the FlashMLA road, same logits, and both
                                  `attend_tables` and `attend_arenas` ran.
    """

    CUTS = (97, 203)           # a 300-token prompt in three chunks, off every alignment

    @classmethod
    def setUpClass(cls):
        import test_v4_chunk_prefill_road as rig  # noqa: E402  (tests/ is on sys.path)
        cls.rig = rig
        g = torch.Generator().manual_seed(5)
        cls.tokens = torch.randint(0, rig.VOCAB, (rig.N_TOK,), generator=g).tolist()

    def setUp(self):
        fm.reset()
        self.addCleanup(fm.reset)

    def _run(self, env, **patches):
        from tnd.models import deepseek_v4_attention as attn_mod
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(attn_mod, "use_split_kernel", return_value=True):
            ctx = [mock.patch.object(fm, k, v) for k, v in patches.items()]
            for c in ctx:
                c.start()
            try:
                _, logits, road_calls, _ = self.rig._run_chunked(self.CUTS, self.tokens)
            finally:
                for c in reversed(ctx):
                    c.stop()
        self.assertEqual(2 * 4, road_calls, "two chunks after the first, four layers")
        return logits

    def test_flag_on_and_the_op_twin_give_the_triton_road_logits(self):
        off = self._run({fm.ENV_FLAG: "0"})
        tables = mock.Mock(wraps=fm.attend_tables)
        arenas = mock.Mock(wraps=fm.attend_arenas)
        on = self._run({fm.ENV_FLAG: "1"},
                       decide=lambda q: (True, "test: the op's twin"),
                       sparse_prefill=fm.sparse_prefill_torch,
                       attend_tables=tables, attend_arenas=arenas)
        self.assertEqual(4, tables.call_count, "the first chunk, four layers")
        self.assertEqual(2 * 4, arenas.call_count, "two later chunks, four layers")
        torch.testing.assert_close(on, off, rtol=1e-4, atol=1e-4)

    def test_flag_on_without_the_op_is_the_triton_road_exactly(self):
        off = self._run({fm.ENV_FLAG: "0"})
        fm.reset()
        with self.assertLogs(LOGGER, level="INFO") as logs:
            on = self._run({fm.ENV_FLAG: "1"},
                           _op_registered=lambda: False)
        self.assertTrue(torch.equal(on, off))
        msgs = [r.getMessage() for r in logs.records]
        self.assertEqual(1, len(msgs), msgs)
        self.assertTrue(msgs[0].startswith("V4 FlashMLA sparse prefill: off (tnd_paged::"))

    def test_only_the_prefill_roads_call_it(self):
        """Decode keeps `sparse_attn_2src`: the module is named in exactly the
        two prefill methods of V4Attention, plus `_o_fp8_rope`, the prefill helper
        that decides whether the op writes `wo_a`'s FP8 input."""
        src = (REPO / "python" / "tnd" / "models" / "deepseek_v4_attention.py").read_text()
        # A caller IMPORTS the module inside its body. A docstring or comment that names
        # it (e.g. `compact_decode_entries`, which documents the workspace gather) is
        # not a call site.
        def imports_it(fn):
            for n in ast.walk(fn):
                if isinstance(n, ast.ImportFrom) and (
                        n.module == "tnd.kernels.v4_flashmla_prefill"
                        or (n.module == "tnd.kernels"
                            and any(a.name == "v4_flashmla_prefill" for a in n.names))):
                    return True
                if isinstance(n, ast.Import) and any(
                        a.name == "tnd.kernels.v4_flashmla_prefill" for a in n.names):
                    return True
            return False

        callers = {node.name for node in ast.walk(ast.parse(src))
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and imports_it(node)}
        self.assertEqual({"forward", "_chunk_attend", "_o_fp8_rope"}, callers)


# ---------------------------------------------------------------------------
# the build

def _cmake_script(script: str) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "gate.cmake"
        path.write_text("cmake_policy(SET CMP0054 NEW)\n" + textwrap.dedent(script))
        return subprocess.run(["cmake", "-P", str(path)], cwd=REPO,
                              capture_output=True, text=True, check=False)


@unittest.skipUnless(shutil.which("cmake"), "cmake not installed")
class BuildGateTest(unittest.TestCase):
    """`tnd_flashmla_sm100_buildable`, executed. OFF unless asked for, nvcc
    >= 12.9 (compute_100f) and Blackwell in scope."""

    CASES = (
        ("OFF", "13.0", "100;103", "OFF"),
        ("ON", "12.9", "80;90;100", "ON"),
        ("ON", "13.0", "80;89;90;100;103", "ON"),
        ("ON", "13.0", "103", "ON"),
        ("ON", "13.0", "100f", "ON"),
        ("ON", "12.8", "80;89;90;100", "OFF"),   # the cu128 DEB job
        ("ON", "13.0", "80;86;89;90", "OFF"),
        ("ON", "", "", "OFF"),                   # host-only configure
    )

    def test_truth_table(self):
        gate = FM_DIR / "flashmla_sm100_gate.cmake"
        for flag, toolkit, archs, expected in self.CASES:
            with self.subTest(flag=flag, toolkit=toolkit, archs=archs):
                r = _cmake_script(f"""
                    include([[{gate}]])
                    set(archs [[{archs}]])
                    tnd_flashmla_sm100_buildable({flag} [[{toolkit}]] "${{archs}}" out)
                    if(NOT out STREQUAL [[{expected}]])
                        message(FATAL_ERROR "expected {expected}, got ${{out}}")
                    endif()
                    """)
                self.assertEqual(0, r.returncode, r.stdout + r.stderr)


@unittest.skipUnless(shutil.which("cmake"), "cmake not installed")
class GencodeStripTest(unittest.TestCase):
    """The subdirectory's strip block, run under cmake against the flag strings
    the CI logs show (the sibling of test_quant_sm100_gates' strip test)."""

    CASES = (
        "-D_GLIBCXX_USE_CXX11_ABI=1 -gencode arch=compute_80,code=sm_80 "
        "-gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 "
        "-gencode arch=compute_103,code=sm_103 -O3",
        "--generate-code=arch=compute_100,code=[compute_100,sm_100] "
        "-gencode=arch=compute_90a,code=sm_90a -O2",
    )

    def test_only_the_family_target_survives(self):
        src = (FM_DIR / "CMakeLists.txt").read_text()
        block = src[src.index('set(_flashmla_flags "${CMAKE_CUDA_FLAGS}")'):
                    src.index('message(STATUS "FlashMLA SM100 TU CUDA flags')]
        for flags in self.CASES:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as d:
                (Path(d) / "CMakeLists.txt").write_text(
                    "cmake_minimum_required(VERSION 3.22)\nproject(strip NONE)\n"
                    f'set(CMAKE_CUDA_FLAGS "{flags}")\n{block}\n'
                    'message(STATUS "STRIPPED=${CMAKE_CUDA_FLAGS}")\n')
                p = subprocess.run(["cmake", "-S", d, "-B", str(Path(d) / "b")],
                                   capture_output=True, text=True)
                self.assertEqual(0, p.returncode, p.stdout + p.stderr)
                line = next(l for l in p.stdout.splitlines() if "STRIPPED=" in l)
                archs = re.findall(r"arch=(compute_\w+),code=(\S+)", line)
                self.assertEqual([("compute_100f", "sm_100f")], archs, line)


class BuildWiringTest(unittest.TestCase):
    """Text checks of the wiring that has no executable form on this host."""

    def setUp(self):
        self.root = (REPO / "CMakeLists.txt").read_text()
        self.sub = (FM_DIR / "CMakeLists.txt").read_text()
        self.bindings = (REPO / "csrc" / "torch_bindings.cpp").read_text()

    def test_the_option_defaults_on_and_the_gate_decides(self):
        """ON everywhere it can build (the gate refuses nvcc < 12.9 or no
        Blackwell); a torch-free build has no op to register, so it is OFF."""
        self.assertRegex(self.root, r'option\(TND_FLASHMLA_SM100 "[^"]*" ON\)')
        self.assertRegex(self.root, r"if\(TND_TORCHFREE\)\s+set\(TND_FLASHMLA_SM100 OFF\)\s+endif\(\)")
        self.assertLess(self.root.index("set(TND_FLASHMLA_SM100 OFF)"),
                        self.root.index("tnd_flashmla_sm100_buildable("))
        self.assertIn("TND_FLASHMLA_SM100 ?= ON", (REPO / "debian" / "rules").read_text())

    def test_the_subdirectory_owns_the_target_and_the_cutlass_root(self):
        self.assertIn("add_subdirectory(csrc/attention/flashmla_sm100)", self.root)
        self.assertIn("add_library(tnd_flashmla_sm100_obj OBJECT", self.sub)
        self.assertNotIn("add_library(tnd_flashmla_sm100_obj", self.root)
        self.assertIn("-gencode arch=compute_100f,code=sm_100f", self.sub)
        self.assertIn("CUDA_ARCHITECTURES OFF", self.sub)
        self.assertIn("target_include_directories(tnd_flashmla_sm100_obj BEFORE PRIVATE",
                      self.sub)
        for call in re.findall(r"target_include_directories\((?:[^()]|\([^()]*\))*\)",
                               self.root, re.S):
            self.assertNotIn("TND_FLASHMLA_CUTLASS_INCLUDE_ROOT", call)

    def test_the_cutlass_pin_is_flashmlas_submodule_by_hash(self):
        self.assertIn("147f5673d0c1c3dcf66f78d677fd647e4a020219.tar.gz", self.root)
        self.assertIn("9f6c53320a85b4a570975e557918cde65168cd311f081920446c238437347dc6",
                      self.root)
        self.assertIn("URL_HASH SHA256=${TND_FLASHMLA_CUTLASS_SHA256}", self.root)

    def test_every_listed_source_exists(self):
        self.assertTrue((VENDOR / "csrc/kernels/sm100/prefill/sparse/fwd/head64/"
                         "instantiations/phase1_h64_k512.cu").is_file())
        self.assertTrue((FM_DIR / "flashmla_sparse_prefill_sm100.cu").is_file())

    def test_the_op_exists_only_when_built(self):
        body = self.bindings.split("#ifdef TND_ENABLE_FLASHMLA_SM100", 1)
        self.assertEqual(2, len(body))
        for needle in ('m.def("flashmla_sparse_prefill(',
                       'm.impl("flashmla_sparse_prefill"'):
            i = self.bindings.index(needle)
            opened = self.bindings.rfind("#ifdef TND_ENABLE_FLASHMLA_SM100", 0, i)
            closed = self.bindings.rfind("#endif", 0, i)
            self.assertGreater(opened, closed, f"{needle} is not under its #ifdef")
        self.assertIn("target_compile_definitions(tnd_paged_cuda PRIVATE "
                      "TND_ENABLE_FLASHMLA_SM100=1)", self.root)

    def test_the_binding_reads_nothing_back_from_the_device(self):
        """Graph capture: shapes from metadata, no `.item()` / host copies."""
        start = self.bindings.index("void flashmla_sparse_prefill_torch(")
        fn = self.bindings[start:self.bindings.index("#endif // TND_ENABLE_FLASHMLA_SM100",
                                                     start)]
        for bad in (".item", ".cpu()", "kCPU", "cudaDeviceSynchronize",
                    "cudaStreamSynchronize", "cudaMemcpy("):
            self.assertNotIn(bad, fn)
        self.assertIn("major == 10", self.bindings)

    def test_the_launcher_includes_no_torch(self):
        src = (FM_DIR / "flashmla_sparse_prefill_sm100.cu").read_text()
        code = "\n".join(l.split("//", 1)[0] for l in src.splitlines())
        self.assertNotIn("#include <torch", code)
        self.assertNotIn("#include <ATen", code)

    def test_the_python_path_has_no_host_reads(self):
        src = (REPO / "python" / "tnd" / "kernels" / "v4_flashmla_prefill.py").read_text()
        tree = ast.parse(src)
        for name in ("gather_workspace", "combine_indices", "sparse_prefill",
                     "attend_tables", "attend_arenas"):
            fn = next(n for n in tree.body
                      if isinstance(n, ast.FunctionDef) and n.name == name)
            seg = ast.get_source_segment(src, fn)
            for bad in (".item(", ".tolist(", ".cpu(", "int(n", "bool("):
                self.assertNotIn(bad, seg, f"{name} reads {bad}")


class VendoredTreeTest(unittest.TestCase):
    """The copy of FlashMLA is the pinned commit, self-contained, and licensed."""

    INC = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.M)

    def test_license_and_provenance(self):
        lic = (VENDOR / "LICENSE").read_text()
        self.assertIn("MIT License", lic)
        self.assertIn("Copyright (c) 2025 DeepSeek", lic)
        readme = (VENDOR / "README.md").read_text()
        self.assertIn(FLASHMLA_COMMIT, readme)
        self.assertIn("147f5673d0c1c3dcf66f78d677fd647e4a020219", readme)

    def test_every_project_include_resolves_inside_the_tree(self):
        """A refresh that needs a header this copy left out fails here, on the
        CPU, instead of in nvcc."""
        roots = [VENDOR / "csrc", VENDOR / "csrc" / "kerutils" / "include"]
        files = [p for p in VENDOR.rglob("*") if p.suffix in (".h", ".cuh", ".cu")]
        self.assertGreater(len(files), 15)
        external = ("cute/", "cutlass/", "cuda", "math_constants.h")
        for f in files:
            for kind, inc in self.INC.findall(f.read_text()):
                if inc.startswith(external) or "/" not in inc and kind == "<":
                    continue                       # CUTLASS/CuTe, CUDA, the C++ library
                cands = [f.parent / inc] + [r / inc for r in roots]
                self.assertTrue(any(c.is_file() for c in cands),
                                f"{f.relative_to(VENDOR)} includes {inc!r}, not vendored")

    def test_debian_copyright_carries_the_notice(self):
        text = (REPO / "debian" / "copyright").read_text()
        self.assertIn("Files: csrc/attention/flashmla_sm100/flashmla/*", text)
        stanza = text.split("Files: csrc/attention/flashmla_sm100/flashmla/*", 1)[1]
        self.assertIn("License: MIT", stanza)
        self.assertIn("Copyright: 2025 DeepSeek", stanza)
        self.assertIn(FLASHMLA_COMMIT, stanza)
        self.assertIn("Permission is hereby granted, free of charge", text)


class WorkspaceBudgetTest(unittest.TestCase):
    """The one tensor this road builds that `sparse_attn_2src` does not is the
    gather workspace. It is NOT the prefill step's largest transient -- one row
    is the latent width (512 bf16 = 1 KiB), which puts a call at single-digit
    to tens of MiB; the 58 GiB peak of plan-2026-10-10 §2.5 is in
    `dsa_index.index_scores`, which has its own ceiling.
    `TND_V4_PREFILL_WS_MAX_MB` is the ceiling an operator sets here: a
    call whose workspace would exceed it goes back to the in-place kernel,
    which serves the same attention reading the two arenas where they are.

    Cost is judged in `ws_refusal`, not in `decide`: whether the kernel CAN
    compute a call does not depend on what the operator will spend. Unset,
    nothing changes -- which is how this ships until a B300 measures what the
    fallback costs in time and saves in memory."""

    def setUp(self):
        fm.reset()
        self.addCleanup(fm.reset)
        self.q = torch.zeros(4, 64, 512, dtype=torch.bfloat16)

    # -- the arithmetic

    def test_workspace_bytes_is_rows_times_latent_times_itemsize(self):
        # 640 keys (128 window + 512 selected) of a bf16 512-wide latent
        self.assertEqual(fm.workspace_bytes(640, self.q), 640 * 512 * 2)
        self.assertEqual(fm.workspace_bytes(0, self.q), 0)
        self.assertEqual(fm.workspace_bytes(-5, self.q), 0, "a negative row count is 0 bytes")
        # 30k keys is 29 MiB per call, per layer -- the number the ceiling is for
        self.assertEqual(fm.workspace_bytes(30_000, self.q), 30_000 * 512 * 2)

    # -- reading the ceiling

    def test_the_ceiling_is_unset_zero_or_megabytes(self):
        for raw, want in (("", 0), ("0", 0), ("64", 64 << 20), ("0.5", 1 << 19)):
            with mock.patch.dict(os.environ, {fm.ENV_WS_MAX_MB: raw}, clear=False):
                self.assertEqual(fm.ws_budget_bytes(), want, raw)
        env = {k: v for k, v in os.environ.items() if k != fm.ENV_WS_MAX_MB}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(fm.ws_budget_bytes(), 0, "absent means no ceiling")

    def test_a_typo_is_ignored_with_a_warning_not_a_silent_fallback(self):
        """A ceiling nobody can parse must not quietly turn FlashMLA off."""
        for raw in ("sixty", "-1", "nan"):
            fm.reset()
            with mock.patch.dict(os.environ, {fm.ENV_WS_MAX_MB: raw}, clear=False), \
                    self.assertLogs(LOGGER, level="WARNING") as logs:
                self.assertEqual(fm.ws_budget_bytes(), 0, raw)
            self.assertIn(fm.ENV_WS_MAX_MB, " ".join(r.getMessage() for r in logs.records))

    # -- the policy, which needs no CUDA

    def test_no_ceiling_refuses_nothing(self):
        env = {k: v for k, v in os.environ.items() if k != fm.ENV_WS_MAX_MB}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertIsNone(fm.ws_refusal(10_000_000, self.q))

    def test_a_workspace_over_the_ceiling_is_refused_and_says_why(self):
        # 30k keys = 29.3 MiB: a 16 MiB ceiling refuses, a 64 MiB one allows
        with mock.patch.dict(os.environ, {fm.ENV_WS_MAX_MB: "16"}, clear=False):
            why = fm.ws_refusal(30_000, self.q)
            self.assertIsNotNone(why)
            self.assertIn("29 MiB", why)
            self.assertIn("sparse_attn_2src", why)
        with mock.patch.dict(os.environ, {fm.ENV_WS_MAX_MB: "64"}, clear=False):
            self.assertIsNone(fm.ws_refusal(30_000, self.q))

    def test_the_boundary_is_inclusive(self):
        exact = (16 << 20) // (512 * 2)
        with mock.patch.dict(os.environ, {fm.ENV_WS_MAX_MB: "16"}, clear=False):
            self.assertIsNone(fm.ws_refusal(exact, self.q), "exactly the ceiling fits")
            self.assertIsNotNone(fm.ws_refusal(exact + 1, self.q))

    # -- how enabled() uses it

    def test_enabled_applies_the_ceiling_only_after_the_correctness_gates(self):
        """A call the kernel cannot take is refused for THAT reason, whatever
        the workspace would have been; and a kernel-ready call is refused for
        cost only when the row count is supplied."""
        # the row count must be OVER the ceiling, or both orders agree and the
        # test cannot tell them apart
        with mock.patch.object(fm, "decide", return_value=(False, "the query is bfloat32")), \
                mock.patch.dict(os.environ, {fm.ENV_WS_MAX_MB: "1"}, clear=False), \
                self.assertLogs(LOGGER, level="INFO") as logs:
            self.assertFalse(fm.enabled(self.q, 30_000))
        msgs = " ".join(r.getMessage() for r in logs.records)
        self.assertIn("bfloat32", msgs)
        self.assertNotIn("ceiling", msgs, "cost must not mask a correctness refusal")

        fm.reset()
        with mock.patch.object(fm, "decide", return_value=(True, "sm_103, op")), \
                mock.patch.dict(os.environ, {fm.ENV_WS_MAX_MB: "1"}, clear=False), \
                self.assertLogs(LOGGER, level="INFO") as logs:
            self.assertTrue(fm.enabled(self.q), "no row count: cost is not judged")
            self.assertFalse(fm.enabled(self.q, 30_000), "over the ceiling")
        self.assertIn("ceiling", " ".join(r.getMessage() for r in logs.records))

    def test_unset_behaves_exactly_as_before(self):
        """The shipped default: a row count changes nothing."""
        env = {k: v for k, v in os.environ.items() if k != fm.ENV_WS_MAX_MB}
        with mock.patch.object(fm, "decide", return_value=(True, "sm_103, op")), \
                mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(fm.enabled(self.q, 10_000_000))

    def test_the_decision_reads_only_shapes(self):
        """It must stay capturable: no `.item()`, no host read of a device
        tensor, so a captured chunk graph replays the road it recorded."""
        src = inspect.getsource(fm.workspace_bytes) + inspect.getsource(fm.ws_refusal)
        for forbidden in (".item()", ".tolist()", ".cpu()", "torch.equal"):
            self.assertNotIn(forbidden, src, forbidden)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    unittest.main()
