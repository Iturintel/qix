"""One ragged forward per step for DeepSeek-V4 (P6 of the V4 SWE-bench
7,500 tok/s per GPU work). The CPU half of the evidence.

`V4ForCausalLM._forward_paged` runs a step that mixes kinds of rows as one forward per kind:
the fresh prompts (padded groups), one forward per context row (chunk 2+,
`prefill_paged(start_pos=p)`), and one forward for the decode rows. Each extra forward
re-reads most of the MoE experts. With ``TND_V4_RAGGED=1`` and ``TND_V4_FEED_FUSED=1`` such a
step runs ONE `V4LayerStack.prefill_ragged` call: the step's rows end to end, each sequence a
segment ``(lo, hi, start)``.

Pinned here, on the CPU toy V4 of `test_v4_chunk_prefill_road` (fp32; CSA ratio 4 with
index_topk 2, so selection is live past 11 tokens; HCA ratio 128; window 8; block 128):

  * the ragged step equals the per-kind step: the logits of every row the runner samples
    (each segment's last row) and every arena byte -- the window slots, the entries at both
    ratios, the indexer lane's keys, the fp32 rings (m, l, acc) of every arena, the
    key-coverage bits. Six mixes: a chunk + decode rows; a tail + a fresh head + decode rows;
    two fresh prompts + one context chunk; a chunk that starts mid-block and mid-window with
    decode rows at a block's first and last position; two context rows; short contexts where
    nothing selects;
  * one forward per step: `prefill_ragged` runs once and `prefill_paged`, `decode_step_paged`,
    `prefill_context_paged` never; the per-kind step makes two forwards or more;
  * a decode step after the ragged step equals one after the per-kind step;
  * with the P4 kernel stood in for by its twin, one feed launch per arena per layer (5 on
    the toy: two CSA layers with an attention arena and an indexer lane each, one HCA layer);
  * the split attention form (`sparse_attn_2src`, its torch twin on the CPU) and the FlashMLA
    form (gather + combine + the op's twin) give the per-kind logits on the same form;
  * the route: flag off, flag on without ``TND_V4_FEED_FUSED`` (one warning), MTP, or a step
    of one kind of row (prompts only, one context row only) keep the per-kind route.

The GPU half (the Triton feed kernel and the split attention kernel on CUDA) is
`tests/test_v4_ragged_forward_gpu.py`. Neither file captures the ragged forward in a CUDA
graph: this phase runs it eagerly.
"""
from __future__ import annotations

import copy
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import test_v4_chunk_prefill_road as road  # noqa: E402
from tnd.kernels import v4_compress_prefill as cp  # noqa: E402
from tnd.kernels import v4_flashmla_prefill as fm  # noqa: E402
from tnd.models import deepseek_v4_attention as attn_mod  # noqa: E402
from tnd.models.deepseek_v4_stack import V4LayerStack  # noqa: E402

BS = road.BS
COLS = 3                      # blocks per sequence: positions 0 .. 383
SEQS = 5
TOL = 1e-4                    # the chunk road's tolerance (test_v4_chunk_prefill_road)
# The arenas on the split and FlashMLA forms. Their torch twins round the attention
# probabilities to bf16, as the kernels do; a logit one fp32 ulp apart (the two roads
# multiply in different shapes) can move one probability by a bf16 step, and a latent
# downstream by ~1.4e-4 (one element of 262,144 on the fresh-prompt mixes). The sampled
# logits still hold TOL.
SPLIT_TOL = 1e-3
ON = {"TND_V4_RAGGED": "1", "TND_V4_FEED_FUSED": "1"}
OFF = {"TND_V4_RAGGED": "0", "TND_V4_FEED_FUSED": "1"}
RUNNER_LOG = "tnd.models.deepseek_v4_runner"


class _Cache:
    # block 0 is never handed out; sequence k owns blocks 1 + 3k .. 3 + 3k
    num_blocks, block_size = 1 + SEQS * COLS, BS


def _blocks(seq: int) -> list[int]:
    return [1 + seq * COLS + k for k in range(COLS)]


_g = torch.Generator().manual_seed(11)
TOKS = torch.randint(0, road.VOCAB, (SEQS, COLS * BS), generator=_g).tolist()

# name -> (history: steps run per kind, the step under test). A row is (sequence, lo, hi):
# tokens lo .. hi - 1 of that sequence. Decode rows come first, as `BatchAssembler` orders
# them, except where a mix interleaves them on purpose.
MIXES = {
    "chunk_and_decodes": (
        [[(0, 0, 97)], [(1, 0, 44)], [(2, 0, 30)], [(3, 0, 20)]],
        [(1, 44, 45), (2, 30, 31), (3, 20, 21), (0, 97, 203)]),
    "tail_fresh_head_and_decodes": (
        [[(0, 0, 97)], [(0, 97, 203)], [(1, 0, 44)], [(2, 0, 30)]],
        [(1, 44, 45), (0, 203, 300), (4, 0, 50), (2, 30, 31)]),
    "two_fresh_prompts_and_a_chunk": (
        [[(0, 0, 97)]],
        [(3, 0, 37), (0, 97, 203), (4, 0, 61)]),
    # 130: block 1, not on a window (130 % 4 == 2) and the chunk crosses the block end at
    # 256; the decode rows sit at a block's first position (128: the ring carries across)
    # and its last (255)
    "mid_block_start": (
        [[(0, 0, 130)], [(1, 0, 128)], [(2, 0, 255)]],
        [(1, 128, 129), (2, 255, 256), (0, 130, 262)]),
    "two_context_rows": (
        [[(0, 0, 97)], [(1, 0, 50)]],
        [(0, 97, 150), (1, 50, 90)]),
    # every context under the window (8) or at most index_topk entries: nothing selects.
    # The fresh prompt is 6 tokens: under 4 (the CSA ratio) the per-kind prefill leaves
    # the indexer lane unseeded (`ShortPromptLaneTest`)
    "short_contexts": (
        [[(0, 0, 5)], [(1, 0, 3)]],
        [(1, 3, 4), (0, 5, 9), (4, 0, 6)]),
}


def _step(m, rows, env, dev="cpu"):
    """One forward through `V4ForCausalLM.forward` with ``rows`` as the batch.
    Returns ``(logits [T, V], the flat row of each sequence's last token)``."""
    ids, pos, sl, bt, qsl = [], [], [], [], [0]
    for seq, lo, hi in rows:
        blk = _blocks(seq)
        ids += TOKS[seq][lo:hi]
        for p in range(lo, hi):
            pos.append(p)
            sl.append(blk[p // BS] * BS + p % BS)
        bt.append(blk)
        qsl.append(qsl[-1] + hi - lo)
    nd = sum(1 for _, lo, hi in rows if hi - lo == 1)

    def t(v):
        return torch.tensor(v, device=dev)
    with mock.patch.dict(os.environ, env), torch.no_grad():
        out = m(t(ids), t(pos), kv_cache=_Cache(), slot_mapping=t(sl), block_table=t(bt),
                query_start_loc=t(qsl), num_decodes=nd, num_prefills=len(rows) - nd,
                max_seq_len=max(hi for _, _, hi in rows))
    return out, [q - 1 for q in qsl[1:]]


def _arenas(m) -> dict:
    """Every live byte the step can write: the window slots of blocks 0 .. nb-1, and per
    arena (ratio 4, ratio 128, the indexer lane) the rings, the entries and the coverage
    bits of those blocks. Block nb is the trash block; padded prompt rows write into it by
    design, so it is left out."""
    nb = _Cache.num_blocks
    out = {"window": m._win.pool[:, :nb * BS]}
    for k, c in m._comps.items():
        for f in ("m", "l", "acc", "entries"):
            out[f"arena[{k}].{f}"] = getattr(c, f)[:, :nb]
        out[f"arena[{k}].keyed"] = c._indexer_keyed[:nb]
    return out


def _assert_same_arenas(tc, a, b, what: str, tol: float = TOL):
    xa, xb = _arenas(a), _arenas(b)
    tc.assertEqual(set(xa), set(xb))
    for k in xa:
        x, y = xa[k], xb[k]
        if x.dtype == torch.bool:
            tc.assertTrue(torch.equal(x, y), f"{what}: {k} differs")
            continue
        fin = torch.isfinite(y)
        tc.assertTrue(torch.equal(torch.isfinite(x), fin), f"{what}: {k}: -inf pattern differs")
        torch.testing.assert_close(x[fin], y[fin], rtol=tol, atol=tol,
                                   msg=lambda msg, k=k: f"{what}: {k}: {msg}")


class _Calls:
    """Counts the stack's forward entry points during one step."""

    NAMES = ("prefill_ragged", "prefill_paged", "decode_step_paged", "prefill_context_paged")

    def __enter__(self):
        # `side_effect`, not `wraps`: with `autospec=True`, Python 3.12.0's mock drops
        # `wraps` and every call returns a MagicMock (fixed in later 3.12 releases).
        self._p = [mock.patch.object(V4LayerStack, n, side_effect=getattr(V4LayerStack, n),
                                     autospec=True) for n in self.NAMES]
        self.mocks = {n: p.start() for n, p in zip(self.NAMES, self._p)}
        return self

    def __exit__(self, *exc):
        for p in reversed(self._p):
            p.stop()

    def count(self, name: str) -> int:
        return self.mocks[name].call_count


def _twin_kernel(calls):
    """Stands in for the Triton feed launch: the twin, finishing in the toy's fp32."""
    def run(comp, layer_row, block_table, starts, lens, kv, score, ape, norm_weight, eps,
            freqs_cis, rd, rotate, fp4_block=32, fp8_round=False):
        calls.append((comp.ratio, comp.width, int(layer_row), int(lens.numel())))
        cp.compressor_feed_torch(comp, layer_row, block_table, starts, lens, kv, score, ape,
                                 norm_weight, eps, freqs_cis, rd, rotate, fp4_block,
                                 dtype=torch.float32)
    return run


def _prefill_twin(*args, rope_fp8=None, **kw):
    """`sparse_prefill` on the CPU: its torch twin. The twin has no fp8 epilogue, and
    the epilogue is off by default, so `attend_arenas` passes ``rope_fp8=None``."""
    assert rope_fp8 is None, "the fp8 epilogue has no torch twin"
    return fm.sparse_prefill_torch(*args, **kw)


class RaggedEqualsPerKindTest(unittest.TestCase):
    """The same step on two copies of one model: ragged on A, per kind on B."""

    @classmethod
    def setUpClass(cls):
        cls.base = {}
        for name, (history, _) in MIXES.items():
            m = road._model()
            for rows in history:
                _step(m, rows, OFF)
            cls.base[name] = m

    def _run(self, name, patch_a=(), patch_both=(), env_a=ON, env_b=OFF):
        """Returns (A, B, A's logits at the sampled rows, B's, A's forward counts)."""
        a, b = copy.deepcopy(self.base[name]), copy.deepcopy(self.base[name])
        rows = MIXES[name][1]
        both = [mock.patch.object(*p) for p in patch_both]
        for p in both:
            p.start()
        try:
            pa = [mock.patch.object(*p) for p in patch_a]
            for p in pa:
                p.start()
            try:
                with _Calls() as calls_a:
                    out_a, last = _step(a, rows, env_a)
            finally:
                for p in reversed(pa):
                    p.stop()
            with _Calls() as calls_b:
                out_b, _ = _step(b, rows, env_b)
        finally:
            for p in reversed(both):
                p.stop()
        self.assertEqual(0, calls_b.count("prefill_ragged"), "the per-kind step went ragged")
        per_kind = sum(calls_b.count(n) for n in _Calls.NAMES[1:])
        self.assertGreaterEqual(per_kind, 2, f"{name}: the per-kind step made {per_kind} forward(s)")
        return a, b, out_a[last], out_b[last], calls_a

    def _check(self, name, arena_tol=TOL, **kw):
        a, b, la, lb, calls = self._run(name, **kw)
        self.assertEqual(1, calls.count("prefill_ragged"), f"{name}: not one ragged forward")
        for n in _Calls.NAMES[1:]:
            self.assertEqual(0, calls.count(n), f"{name}: the ragged step also ran {n}")
        torch.testing.assert_close(la, lb, rtol=TOL, atol=TOL,
                                   msg=lambda msg: f"{name}: sampled logits: {msg}")
        _assert_same_arenas(self, a, b, name, arena_tol)
        return a, b

    def test_chunk_and_decodes(self):
        a, b = self._check("chunk_and_decodes")
        # the rings carry on: a decode step after the ragged step equals one after the per-kind step
        nxt = [(1, 45, 46), (2, 31, 32), (3, 21, 22)]
        da, _ = _step(a, nxt, OFF)
        db, _ = _step(b, nxt, OFF)
        torch.testing.assert_close(da, db, rtol=TOL, atol=TOL)

    def test_tail_fresh_head_and_decodes(self):
        self._check("tail_fresh_head_and_decodes")

    def test_two_fresh_prompts_and_a_chunk(self):
        self._check("two_fresh_prompts_and_a_chunk")

    def test_mid_block_start(self):
        a, b = self._check("mid_block_start")
        nxt = [(1, 129, 130), (2, 256, 257)]
        da, _ = _step(a, nxt, OFF)
        db, _ = _step(b, nxt, OFF)
        torch.testing.assert_close(da, db, rtol=TOL, atol=TOL)

    def test_two_context_rows(self):
        self._check("two_context_rows")

    def test_short_contexts_select_nothing(self):
        self._check("short_contexts")

    def test_the_feed_kernel_launches_once_per_arena_per_layer(self):
        calls = []
        self._check("chunk_and_decodes",
                    patch_a=[(cp, "feed_fused_ok", lambda *a, **k: True),
                             (cp, "compressor_feed", _twin_kernel(calls))])
        # two CSA layers (attention arena + indexer lane) and one HCA layer, every
        # segment of the step in each launch
        self.assertEqual(5, len(calls), calls)
        self.assertEqual({4}, {n for *_, n in calls}, "every launch carries the 4 segments")

    def test_split_attention_form(self):
        split = (attn_mod, "use_split_kernel", lambda t: True)
        for name in ("tail_fresh_head_and_decodes", "two_fresh_prompts_and_a_chunk",
                     "mid_block_start"):
            with self.subTest(mix=name):
                self._check(name, arena_tol=SPLIT_TOL, patch_both=[split])

    def test_flashmla_form(self):
        fm.reset()
        self.addCleanup(fm.reset)
        arenas = mock.Mock(wraps=fm.attend_arenas)
        env = {**ON, fm.ENV_FLAG: "1"}
        self._check("tail_fresh_head_and_decodes", arena_tol=SPLIT_TOL, env_a=env,
                    patch_both=[(attn_mod, "use_split_kernel", lambda t: True)],
                    patch_a=[(fm, "decide", lambda q: (True, "test: the op's twin")),
                             (fm, "sparse_prefill", _prefill_twin),
                             (fm, "attend_arenas", arenas)])
        self.assertEqual(4, arenas.call_count, "one FlashMLA launch per layer for the whole step")

    def test_scoring_blocks_without_indexer_keys_is_refused(self):
        """Selection drops entries, so every block it scores must hold persisted
        indexer keys -- the chunk and decode roads' refusal, here once per step."""
        a = copy.deepcopy(self.base["chunk_and_decodes"])
        a._comps["index"]._indexer_keyed.zero_()
        # the ragged step's own refusal, not the chunk road's or the decode step's
        with self.assertRaisesRegex(NotImplementedError,
                                    "a ragged step scores .* no persisted indexer keys"):
            _step(a, MIXES["chunk_and_decodes"][1], ON)


class ShortPromptLaneTest(unittest.TestCase):
    """A fresh prompt shorter than the CSA ratio (4) closes no entry. The ragged step
    still feeds the indexer lane its tokens, as a decode step does; the per-kind
    prefill does not (`V4Attention.forward` runs the indexer only when the compressor
    returned entries), so it is not the reference here. The reference is the same
    prompt decoded token by token."""

    def test_the_lane_ring_equals_the_token_by_token_decode(self):
        m = road._model()
        _step(m, [(0, 0, 5)], OFF)
        a, ref = copy.deepcopy(m), copy.deepcopy(m)
        _step(a, [(0, 5, 6), (4, 0, 3)], ON)
        _step(ref, [(0, 5, 6)], OFF)
        for p in range(3):
            _step(ref, [(4, p, p + 1)], OFF)
        blk = _blocks(4)[0]
        for k, c in a._comps.items():
            for f in ("m", "l", "acc"):
                x, y = getattr(c, f)[:, blk], getattr(ref._comps[k], f)[:, blk]
                fin = torch.isfinite(y)
                self.assertTrue(torch.equal(torch.isfinite(x), fin), f"arena[{k}].{f}")
                torch.testing.assert_close(x[fin], y[fin], rtol=TOL, atol=TOL)


class RaggedIndexQueryTest(unittest.TestCase):
    """The ragged step builds the indexer query with ONE `index_query_rows` call per
    selecting CSA layer, at every row's own position (``rg.pos``), in place of
    `V4Indexer.decode_query`'s torch chain (row 1 of the
    2026-10-14 V4 chunk copy census). The fused gate is forced on and the torch twin of the kernel
    (`test_v4_index_prefill_fused._rows_twin`) stands in for it: the logits equal the
    unpatched ragged step's only if the positions handed over are the rows' own."""

    def test_fused_query_at_each_rows_position(self):
        import test_v4_index_prefill_fused as fq
        from tnd.kernels import v4_index_prefill as K
        from tnd.models import deepseek_v4_compressor as C
        for name in ("chunk_and_decodes", "mid_block_start", "two_context_rows"):
            with self.subTest(mix=name):
                base = road._model()
                for rows in MIXES[name][0]:
                    _step(base, rows, OFF)
                a, b = copy.deepcopy(base), copy.deepcopy(base)
                rows = MIXES[name][1]
                with _Calls() as calls_b:
                    want, last = _step(b, rows, ON)
                self.assertEqual(1, calls_b.count("prefill_ragged"))
                seen, decode = [], [0]
                real = C.V4Indexer.decode_query

                def counted(self_, *args, **kw):
                    decode[0] += 1
                    return real(self_, *args, **kw)
                with mock.patch.object(K, "index_query_rows", fq._rows_twin(seen)), \
                        mock.patch.object(C, "_fused_prefill_index_ok", lambda x: True), \
                        mock.patch.object(C.V4Indexer, "decode_query", counted), \
                        _Calls() as calls_a:
                    got, _ = _step(a, rows, ON)
                self.assertEqual(1, calls_a.count("prefill_ragged"))
                # `decode_query` is the shared entry (DEC-1 R1): every call reaches the kernel
                self.assertGreater(len(seen), 0, f"{name}: no CSA layer selected in this mix")
                self.assertEqual(len(seen), decode[0], f"{name}: a call took the torch chain")
                want_pos = torch.tensor([p for _, lo, hi in rows for p in range(lo, hi)])
                for pos in seen:
                    self.assertTrue(torch.equal(pos.cpu(), want_pos), f"{name}: positions")
                torch.testing.assert_close(got[last], want[last], rtol=0, atol=0)


class RouteTest(unittest.TestCase):
    """Which steps take the ragged forward."""

    def _ragged_calls(self, history, rows, env, model=None):
        m = model if model is not None else road._model()
        for h in history:
            _step(m, h, OFF)
        with _Calls() as calls:
            _step(m, rows, env)
        return calls.count("prefill_ragged")

    def test_flag_off_never_and_on_by_default(self):
        """``TND_V4_RAGGED=0`` never takes the ragged route; with neither flag
        set it does (both default ON since 2026-10-13: c64 prompt tok/s 6,095
        -> 7,976 on a B300 with the fused feed)."""
        history, rows = MIXES["chunk_and_decodes"]
        self.assertEqual(0, self._ragged_calls(history, rows, OFF))
        env = {k: v for k, v in os.environ.items() if k not in ON}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(1, self._ragged_calls(history, rows, {}))

    def test_flag_on_without_the_fused_feed_warns_once(self):
        history, rows = MIXES["chunk_and_decodes"]
        env = {"TND_V4_RAGGED": "1", "TND_V4_FEED_FUSED": "0"}
        from tnd.models import deepseek_v4_runner as runner_mod
        runner_mod._RAGGED_WARNED.clear()
        with self.assertLogs(RUNNER_LOG, level="WARNING") as logs:
            self.assertEqual(0, self._ragged_calls(history, rows, env))
        msgs = [r.getMessage() for r in logs.records if "TND_V4_RAGGED" in r.getMessage()]
        self.assertEqual(1, len(msgs), msgs)
        self.assertIn("TND_V4_FEED_FUSED=1", msgs[0])

    def test_one_kind_of_row_keeps_the_per_kind_route(self):
        # prompts only: one padded group; one context row only: one chunk forward
        self.assertEqual(0, self._ragged_calls([], [(0, 0, 40), (1, 0, 33)], ON))
        self.assertEqual(0, self._ragged_calls([[(0, 0, 97)]], [(0, 97, 150)], ON))

    def test_mtp_mixed_step_takes_the_ragged_route(self):
        """With MTP on, a step of a decode row and a prompt chunk takes the same ONE
        ragged forward as with MTP off (the unified decode road). Like its sibling
        route tests it counts ragged forwards only; `_check` pins that no per-kind
        forward runs beside one."""
        with mock.patch.dict(os.environ, {"TND_V4_MTP": "1"}):
            m = road._model()
        self.assertTrue(m.spec_active)
        self.assertEqual(1, self._ragged_calls([[(0, 0, 30)], [(1, 0, 20)]],
                                               [(1, 20, 21), (0, 30, 60)], ON, model=m))


class StackApiTest(unittest.TestCase):
    """`V4LayerStack.prefill_ragged` called directly."""

    def setUp(self):
        self.m = road._model()
        _step(self.m, [(0, 0, 20)], OFF)            # builds the arenas
        self.seq = [(1, 0, 6), (0, 20, 21)]

    def _args(self):
        ids, pos, sl, bt = [], [], [], []
        for seq, lo, hi in self.seq:
            blk = _blocks(seq)
            ids += TOKS[seq][lo:hi]
            pos += list(range(lo, hi))
            sl += [blk[p // BS] * BS + p % BS for p in range(lo, hi)]
            bt.append(blk)
        return (torch.tensor(ids), torch.tensor(pos), self.m._win, torch.tensor(bt),
                torch.tensor(sl))

    def test_one_logit_row_per_segment_at_its_last_row(self):
        with torch.no_grad():
            logits, rows = self.m.stack.prefill_ragged(*self._args(), [(0, 6, 0), (6, 7, 20)],
                                                       comps=self.m._comps)
        self.assertEqual((2, road.VOCAB), tuple(logits.shape))
        self.assertEqual([5, 6], rows.tolist())

    def test_refuses_segments_that_do_not_tile_the_rows(self):
        for segs in ([(0, 5, 0), (6, 7, 20)], [(0, 6, 0)], [(0, 6, 0), (6, 6, 20)],
                     [(0, 6, -1), (6, 7, 20)]):
            with self.subTest(segs=segs), self.assertRaises(ValueError), torch.no_grad():
                self.m.stack.prefill_ragged(*self._args(), segs, comps=self.m._comps)

    def test_a_dummy_segment_writes_into_the_trash_block(self):
        """A segment whose first slot is -1 (a dummy row) has its block-table row
        replaced by the trash block, so its compressor writes cannot land in the
        live blocks it names -- as `_decode_paged` steers its dummy rows."""
        _step(self.m, [(1, 0, 6)], OFF)
        self.seq = [(0, 20, 30), (1, 6, 7)]
        ids, pos, win, bt, sl = self._args()
        sl[-1] = -1
        live = _blocks(1)[0]
        trash = self.m._trash_block
        before = {k: [getattr(c, f)[:, live].clone() for f in ("m", "l", "acc", "entries")]
                  for k, c in self.m._comps.items()}
        trash_m = self.m._comps[4].m[:, trash].clone()
        with torch.no_grad():
            self.m.stack.prefill_ragged(ids, pos, win, bt, sl, [(0, 10, 20), (10, 11, 6)],
                                        comps=self.m._comps, trash_block=trash)
        for k, c in self.m._comps.items():
            for f, old in zip(("m", "l", "acc", "entries"), before[k]):
                self.assertTrue(torch.equal(getattr(c, f)[:, live], old), f"arena[{k}].{f}")
        self.assertFalse(torch.equal(self.m._comps[4].m[:, trash], trash_m),
                         "the dummy row's feed did not reach the trash block")

    def test_refuses_without_the_arenas(self):
        with self.assertRaises(ValueError), torch.no_grad():
            self.m.stack.prefill_ragged(*self._args(), [(0, 6, 0), (6, 7, 20)], comps=None)


if __name__ == "__main__":
    unittest.main()
