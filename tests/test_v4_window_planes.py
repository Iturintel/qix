"""DeepSeek-V4-Flash window planes (D0).

A **plane** holds the sliding-window K/V of one block (all layers). The C++ block
manager decides which block has which plane (V4.1 built that half; its rules are pinned
in tests/test_block_manager.cpp and tests/test_scheduler_core.cpp). ``Book`` below applies
the same hold rule in Python to build the plane tables the engine would send. Planes are
numbered apart from block ids, so a runner that addressed blocks instead of planes reads
the wrong rows and fails here.

What is pinned, on CPU:

1. Exactness. ``V4ForCausalLM`` logits with planes equal the token-slot store's, bit for
   bit, with the CSA compressor state per block and on the planes (W6), over:
   - a prompt whose first step writes 10 tokens and whose second writes 390, so a middle
     block gets no plane and is written through a **stage** (a plane only the model hands
     out, for one step);
   - a mixed step (one row decodes while another prefills) and two-row decode steps;
   - a prefix hit at a block whose plane was kept;
   - a hit whose last plane was evicted, which starts one block earlier.
2. The store: ``store_slots`` returns its argument with planes off (the default path is
   untouched); stages are numbered from P; no stage overflows; a numpy bind (the model
   runner's) equals a tensor bind; a forward without a table leaves the step's map alone.
3. The budget: 6,880 B/token on the real V4-Flash config with planes and the CSA
   compressor state on them (W6; 9,400 with the state per block), 53,432 without; the
   plane-store reserve.
4. ``serve._v4_window_planes``: off by default; P = 4 x max_num_seqs + cached and the
   stage count published; a block size other than the window refused; other checkpoints
   ignored.
5. ``GenerationModelRunner``: binds once per step for a model that binds itself, and sends
   that model no keyword.

    python3 -m pytest tests/test_v4_window_planes.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402

BS = 128                # V4-Flash's block size and window: planes need them equal
PLANES, STAGES = 40, 6
FIRST_PLANE = 7         # Book's ids start here, so no plane id equals its block id
VOCAB = 64
CFG = dict(
    architectures=["DeepseekV4ForCausalLM"],
    compress_ratios=[0, 4, 128, 4, 0], num_hidden_layers=4,
    hidden_size=64, num_attention_heads=4, head_dim=32, qk_rope_head_dim=8,
    q_lora_rank=32, o_lora_rank=8, o_groups=2, sliding_window=BS,
    vocab_size=VOCAB, rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=2,
    n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
    num_hash_layers=1, n_shared_experts=1, scoring_func="sqrtsoftplus",
    routed_scaling_factor=1.5, swiglu_limit=10.0, hc_mult=4,
    hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
    num_nextn_predict_layers=0,
)
_REF = os.path.join(os.path.dirname(_HERE), "docs", "models", "reference")


class _Cache:
    num_blocks, block_size = 16, BS


def _model(planes: int = 0, state: bool = True):
    """``state``: with planes, the CSA compressor state on them too (W6,
    ), else per block (the A/B override
    ``TND_V4_STATE_PLANES=0``). The fused writers are patched away so the CPU rule of
    `state_planes_engaged` holds on any host."""
    from tnd.models import deepseek_v4_paged_window as pw
    torch.manual_seed(0)
    with mock.patch.dict(os.environ, {"TND_V4_WINDOW_PLANES": "0"}):
        m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024, dtype=torch.float32)
    if planes:
        env = {} if state else {"TND_V4_STATE_PLANES": "0"}
        with mock.patch.object(pw, "fused_ring_writers", lambda: ""), \
                mock.patch.dict(os.environ, env):
            if state:
                os.environ.pop("TND_V4_STATE_PLANES", None)
            m.set_window_planes(planes, STAGES)
        assert m.state_planes == state, m._state_planes_why
    return m


#: (planes, state on planes): the token-slot store, planes with the state per block,
#: planes with the state on them (W6). Every arm must give the first arm's logits.
ARMS = ((0, False), (PLANES, False), (PLANES, True))


class Book:
    """The C++ hold rule (`BlockManager::sync_window_planes`): before a step of ``s``
    tokens from ``c``, the blocks overlapping [c - W + 1, c - 1] must have planes (they
    are read), and the blocks overlapping [c + s - W + 1, c + s - 1] get one (written now,
    read next step)."""

    def __init__(self):
        self.plane, self.next = {}, FIRST_PLANE

    @staticmethod
    def need(x):
        if x <= 0:
            return []
        return list(range(max(0, x - BS + 1) // BS, (x - 1) // BS + 1))

    def step(self, blocks, c, s):
        for i in self.need(c):
            assert blocks[i] in self.plane, f"block {blocks[i]} is read but has no plane"
        for i in self.need(c + s):
            if blocks[i] not in self.plane:
                assert self.next < PLANES, "the test ran out of planes"
                self.plane[blocks[i]] = self.next
                self.next += 1

    def row(self, blocks, width):
        return [self.plane.get(b, -1) for b in blocks] + [-1] * (width - len(blocks))


def _call(m, rows, book=None):
    """``rows``: [(tokens, start, blocks)], decode rows first. With a book each row's
    step is booked and the plane table sent. Returns each row's last logits."""
    toks, pos, sm, bts, pts = [], [], [], [], []
    width = max(len(b) for _, _, b in rows)
    for t, start, blocks in rows:
        n = len(t)
        if book is not None:
            book.step(blocks, start, n)
        toks.append(torch.tensor(t))
        p = torch.arange(start, start + n)
        pos.append(p)
        sm.append(torch.tensor([blocks[q // BS] * BS + q % BS for q in p.tolist()]))
        bts.append(torch.tensor(blocks + [0] * (width - len(blocks)), dtype=torch.int32))
        if book is not None:
            pts.append(torch.tensor(book.row(blocks, width), dtype=torch.int32))
    lens = [len(t) for t, _, _ in rows]
    qsl = torch.tensor([0] + np.cumsum(lens).tolist())
    nd = sum(1 for n in lens if n == 1)
    kw = {"window_plane_table": torch.stack(pts)} if book is not None else {}
    with torch.no_grad():
        out = m(torch.cat(toks), torch.cat(pos), kv_cache=_Cache(),
                slot_mapping=torch.cat(sm), block_table=torch.stack(bts),
                query_start_loc=qsl, num_decodes=nd, num_prefills=len(rows) - nd,
                max_seq_len=max(s + len(t) for t, s, _ in rows), **kw)
    return out[qsl[1:] - 1]


class Exactness(unittest.TestCase):
    """Planes move where the window lives, never what it holds."""

    def setUp(self):
        self.g = torch.Generator().manual_seed(17)

    def _tokens(self, n):
        return torch.randint(0, VOCAB, (n,), generator=self.g).tolist()

    def _both(self, script, check=None):
        """Run ``script`` (steps; each a list of rows, or a callable building them from
        the logits so far) through a token-slot model and two plane models (the CSA
        state per block, and on the planes: W6).

        Logits alone can miss a wrong compressor state (index_topk = 2 selects few
        entries), so the arenas are compared too: every arm's closed entries (per
        block in all three), and the W6 arm's ring on each block's plane against the
        per-block arm's ring of that block, bit for bit."""
        logs, finals = [], []
        for planes, state in ARMS:
            m, book, got = _model(planes, state), (Book() if planes else None), []
            for k, step in enumerate(script):
                rows = step(got) if callable(step) else step
                got.append(_call(m, rows, book))
                if planes and check is not None:
                    check(k, m, book)
            logs.append(got)
            finals.append((m, book))
            if planes:
                self.assertEqual(int(m._win.stage_overflow), 0, "a step ran out of stages")
            if state:
                self.assertEqual(int(m._comps[4].state_faults), 0)
        for arm, other in zip(ARMS[1:], logs[1:]):
            for k, (a, b) in enumerate(zip(logs[0], other)):
                self.assertTrue(torch.equal(a, b), f"arm {arm} step {k}: max diff "
                                f"{(a - b).abs().max().item() if a.shape == b.shape else a.shape}")

        def entries(c):
            return c.packed.data if getattr(c, "packed", None) is not None else c.entries

        ref = finals[0][0]
        for arm, (m, _) in zip(ARMS[1:], finals[1:]):
            for r in (4, 128, "index"):
                self.assertTrue(torch.equal(entries(ref._comps[r]), entries(m._comps[r])),
                                f"arm {arm}: comps[{r!r}] entries differ")
        per_block, (on_planes, book) = finals[1][0], finals[2]
        self.assertTrue(book.plane)
        for r in (4, "index"):
            a, b = per_block._comps[r], on_planes._comps[r]
            self.assertIsNone(a.plane_of)
            self.assertIsNotNone(b.plane_of)
            for name in ("m", "l", "acc"):
                for blk, pl in book.plane.items():
                    self.assertTrue(torch.equal(getattr(a, name)[:, blk], getattr(b, name)[:, pl]),
                                    f"comps[{r!r}].{name}: block {blk} vs its plane {pl}")
        return logs[-1]

    def test_chunks_a_mixed_step_and_decodes(self):
        a, b = self._tokens(400), self._tokens(300)
        A, B = [3, 5, 8, 2], [9, 11, 12]
        staged = []

        def check(k, m, book):
            if k == 1:   # A wrote [10, 400): its block 5 (index 1) had no plane
                staged.append(int(m._win.b2p[5]))

        def mixed(got):
            return [([int(got[1][0].argmax())], 400, A), (b, 0, B)]

        def decode(k):
            def rows(got):
                last = got[-1]
                return [([int(last[0].argmax())], 401 + k, A),
                        ([int(last[1].argmax())], 300 + k, B)]
            return rows

        self._both([[(a[:10], 0, A)], [(a[10:], 10, A)], mixed]
                   + [decode(k) for k in range(4)], check)
        self.assertEqual(len(staged), 2)              # one per planes arm (state per block, W6)
        for s in staged:
            self.assertGreaterEqual(s, PLANES, "block 5 must be written through a stage")

    def test_a_hit_starts_at_a_kept_plane(self):
        a = self._tokens(256)
        c = a + self._tokens(40)
        A, C = [3, 5], [3, 5, 12]           # C shares A's two blocks
        self._both([[(a[:128], 0, A)], [(a[128:], 128, A)], [(c[256:], 256, C)]])

    def test_a_hit_whose_plane_was_evicted_starts_earlier(self):
        a = self._tokens(256)
        c = a + self._tokens(40)
        A, C = [3, 5], [3, 5, 12]
        logs = []
        for planes, state in ARMS:
            m, book = _model(planes, state), (Book() if planes else None)
            _call(m, [(a[:128], 0, A)], book)          # block 3 gets a plane
            _call(m, [(a[128:], 128, A)], book)        # block 5 gets a plane
            if book is not None:
                del book.plane[5]                      # ... which was evicted
            # The scheduler's rule: start at 128, whose last block (3) kept its plane.
            logs.append(_call(m, [(c[128:], 128, C)], book))
        for got in logs[1:]:
            self.assertTrue(torch.equal(logs[0], got))

    def test_two_resumes_from_one_plane_leave_it_intact(self):
        """I5 of two requests resume from the
        same cached block (5) in one step, each carries its state from 5's plane into a
        block of its own, then both decode across a block end (384: 12 -> 13, 14 -> 15).
        Every arm gives the token-slot arm's logits, and 5's plane holds the same ring
        bytes after the resumes as before (the carry is a copy)."""
        a = self._tokens(256)
        x1, x2 = self._tokens(126), self._tokens(126)
        A, C1, C2 = [3, 5], [3, 5, 12, 13], [3, 5, 14, 15]
        snap = {}

        def ring(m, book):
            p = book.plane[5]
            return [t[:, p].clone() for k in (4, "index")
                    for t in (m._comps[k].m, m._comps[k].l, m._comps[k].acc)]

        def check(k, m, book):
            if m.state_planes and k in (1, 2):
                snap[k] = ring(m, book)

        def decode(k):
            def rows(got):
                last = got[-1]
                return [([int(last[0].argmax())], 382 + k, C1),
                        ([int(last[1].argmax())], 382 + k, C2)]
            return rows

        # decode 382 .. 388: the entry carried across 384 (entry 96, opened at 380)
        # closes at 387, so a lost carry shows in the logits of 387 and 388
        self._both([[(a[:128], 0, A)], [(a[128:], 128, A)],
                    [(x1, 256, C1), (x2, 256, C2)]] + [decode(k) for k in range(7)], check)
        self.assertEqual(sorted(snap), [1, 2])
        for before, after in zip(snap[1], snap[2]):
            self.assertTrue(torch.equal(before, after), "a resume rewrote the shared plane's ring")
        self.assertTrue(bool((snap[2][1] > 0).any()), "the shared plane holds no open entry")


class Store(unittest.TestCase):

    def test_planes_off_is_the_identity(self):
        m = _model()
        _call(m, [(list(range(5)), 0, [3])])
        s = torch.arange(10)
        self.assertIs(m._win.store_slots(s), s)
        self.assertIsNone(m._win.b2p)
        self.assertFalse(m.uses_window_planes)

    def test_the_store_holds_planes_not_blocks(self):
        m = _model(PLANES)
        _call(m, [(list(range(5)), 0, [3])], Book())
        self.assertEqual(m._win.pool.shape[1], (PLANES + STAGES) * BS + 1)
        self.assertEqual(m._win.trash, (PLANES + STAGES) * BS)
        # block 3 holds Book's first plane; slot 3*128 + 4 moves there
        self.assertEqual(int(m._win.store_slots(torch.tensor([3 * BS + 4]))),
                         FIRST_PLANE * BS + 4)
        # a block with no plane writes to the trash row; -1 stays -1
        got = m._win.store_slots(torch.tensor([6 * BS, -1])).tolist()
        self.assertEqual(got, [m._win.trash, -1])

    def test_the_slot_memo_maps_a_step_once(self):
        """Inside `slot_memo` the same unchanged slots tensor maps once; an in-place
        change, another tensor, or leaving the memo maps again."""
        m = _model(PLANES)
        _call(m, [(list(range(5)), 0, [3])], Book())
        w = m._win
        s = torch.tensor([3 * BS + 4, 6 * BS, -1])
        want = w.store_slots(s).tolist()
        with w.slot_memo():
            a = w.store_slots(s)
            self.assertIs(w.store_slots(s), a)                   # same step: no recompute
            self.assertIs(w.store_slots(s.reshape(-1)), a)       # a layer's view of the same bytes
            self.assertEqual(a.tolist(), want)
            with w.slot_memo():                                   # nested: the outer memo
                self.assertIs(w.store_slots(s), a)
            s2 = s.clone()
            self.assertIsNot(w.store_slots(s2), a)               # other bytes
            self.assertEqual(w.store_slots(s[:2]).tolist(), want[:2])   # another shape
            s[1] = 3 * BS + 5                                     # written in place
            self.assertEqual(w.store_slots(s).tolist()[1], FIRST_PLANE * BS + 5)
        self.assertIsNone(w._slot_memo)
        self.assertIsNot(w.store_slots(s), w.store_slots(s))     # no memo outside
        with torch.inference_mode():                              # the served forward's mode
            si = torch.tensor([3 * BS + 4, -1])
            with w.slot_memo():
                a = w.store_slots(si)
                self.assertIs(w.store_slots(si), a)
                self.assertEqual(a.tolist(), [FIRST_PLANE * BS + 4, -1])

    def _memo_seen(self, planes: int, rows_of):
        """Run a prompt step and a chunk step; per layer, whether `slot_memo` was open
        while the attention ran, and the memo after the steps."""
        from tnd.models.deepseek_v4_attention import V4Attention
        m, seen = _model(planes), []
        orig = V4Attention.forward

        def spy(attn, *a, **k):
            seen.append(getattr(m._win, "_slot_memo", None) is not None)
            return orig(attn, *a, **k)
        book = Book() if planes else None
        with mock.patch.object(V4Attention, "forward", spy):
            for rows in rows_of:
                _call(m, rows, book)
        return seen, getattr(m._win, "_slot_memo", None)

    def test_a_prompt_step_maps_its_slots_once(self):
        """every layer of a prompt step and of a later
        chunk runs inside the window's `slot_memo`, so `store_slots` maps the step's
        slots once per forward (528 of ~2,600 kernels of a 16,384-row B200 step were
        the map, repeated per layer); the memo closes with the forward."""
        a = [t % VOCAB for t in range(200)]
        seen, after = self._memo_seen(PLANES, [[(a[:150], 0, [3, 5])],
                                               [(a[150:], 150, [3, 5])]])
        self.assertEqual(len(seen), 2 * CFG["num_hidden_layers"])
        self.assertTrue(all(seen), seen)
        self.assertIsNone(after)

    def test_planes_off_opens_no_memo(self):
        """Without planes `store_slots` is the identity: the prefill loop opens nothing."""
        seen, after = self._memo_seen(0, [[(list(range(20)), 0, [3])]])
        self.assertTrue(seen and not any(seen))
        self.assertIsNone(after)

    def test_a_numpy_bind_equals_a_tensor_bind(self):
        bt = np.array([[3, 5, 8, 0], [9, 11, 0, 0]], dtype=np.int32)
        pt = np.array([[7, 8, -1, -1], [-1, 10, -1, -1]], dtype=np.int32)
        sm = np.array([9 * BS + p for p in range(200)], dtype=np.int64)    # row 2 prefills
        maps = []
        for form in ("np", "torch"):
            m = _model(PLANES)
            m._window(_Cache(), "cpu", torch.float32)
            if form == "np":
                m.bind_window_planes(bt, pt, sm, max_seq_len=256)
            else:
                m.bind_window_planes(torch.from_numpy(bt), torch.from_numpy(pt),
                                     torch.from_numpy(sm))
            maps.append(m._win.b2p.clone())
        self.assertTrue(torch.equal(maps[0], maps[1]))
        b2p = maps[0]
        self.assertEqual([int(b2p[i]) for i in (3, 5, 11)], [7, 8, 10])
        self.assertEqual(int(b2p[9]), PLANES)      # written, no plane: the first stage
        self.assertEqual(int(b2p[8]), -1)          # neither
        self.assertEqual(int(b2p[-1]), -1)         # the sink

    def test_a_forward_without_a_table_keeps_the_step_map(self):
        """The model runner binds once per step; the forwards and replays of that step
        (the overlap split's two halves) come with no table and must not reset it."""
        m = _model(PLANES)
        book = Book()
        _call(m, [(list(range(5)), 0, [3])], book)
        before = m._win.b2p.clone()
        _call(m, [([1], 5, [3])])                      # no table
        self.assertTrue(torch.equal(m._win.b2p, before))

    def test_a_table_for_a_model_without_planes_is_refused(self):
        m = _model()
        with self.assertRaisesRegex(ValueError, "window planes"):
            _call(m, [(list(range(5)), 0, [3])], Book())

    def test_planes_are_fixed_once_the_store_exists(self):
        m = _model(PLANES)
        m._window(_Cache(), "cpu", torch.float32)
        with self.assertRaises(RuntimeError):
            m.set_window_planes(8, 2)

    def test_a_block_size_other_than_the_window_is_refused(self):
        m = _model(PLANES)

        class Small:
            num_blocks, block_size = 16, 64
        with self.assertRaisesRegex(ValueError, "block_size"):
            m._window(Small(), "cpu", torch.float32)

    def test_the_model_reads_the_published_counts(self):
        env = {"TND_V4_WINDOW_PLANES": "1", "TND_WINDOW_PLANES": "40",
               "TND_V4_WINDOW_STAGE_PLANES": "6"}
        with mock.patch.dict(os.environ, env):
            m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=256, dtype=torch.float32)
        self.assertEqual((m.window_planes, m.window_stage_planes), (40, 6))
        # V4.1's publication alone (no V4 flag) leaves V4-Flash off
        with mock.patch.dict(os.environ, {"TND_V4_WINDOW_PLANES": "0", "TND_WINDOW_PLANES": "40"}):
            m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=256, dtype=torch.float32)
        self.assertEqual(m.window_planes, 0)

    def test_a_ring_read_without_a_plane_is_counted(self):
        """I4 of with the CSA state on the
        planes, a live row whose state sits on a block with no plane is never silent.
        A graph-safe plan counts it in ``state_faults`` (and reads the trash row); an
        eager plan and the torch carry refuse it. A dummy row (trash block) and a row
        at position 0 carry nothing and are not counted."""
        m = _model(PLANES)
        m._window(_Cache(), "cpu", torch.float32)
        c = m._comps[4]
        self.assertIsNotNone(c.plane_of)
        self.assertIsNotNone(m._comps["index"].plane_of)
        m.bind_window_planes(torch.tensor([[3, 5]]), torch.tensor([[9, -1]]))   # 5: no plane
        t = c.trash_block
        bt = torch.tensor([[3, 5], [3, 5], [t, t], [5, 3]])
        pos = torch.tensor([100, 200, 200, 0])
        plan = c.plan(bt, pos, graph_safe=True, need_entries=False)
        self.assertEqual(int(c.state_faults), 1)                 # row 1 only
        self.assertEqual(plan["src"].tolist(), [9, c.ring_trash, c.ring_trash, c.ring_trash])
        with self.assertRaisesRegex(ValueError, "no window plane"):
            c.plan(bt[:2], pos[:2], need_entries=False)
        with self.assertRaisesRegex(ValueError, "no window plane"):
            c._assert_carried_state(0, 5, 50)
        with self.assertRaisesRegex(ValueError, "no window plane"):
            c.carry_across(0, 5, 3)

    def test_a_bind_before_the_store_exists_is_kept(self):
        m = _model(PLANES)
        m.bind_window_planes(np.array([[3]], dtype=np.int32), np.array([[9]], dtype=np.int32),
                             np.array([3 * BS], dtype=np.int64))
        m._window(_Cache(), "cpu", torch.float32)
        self.assertEqual(int(m._win.b2p[3]), 9)


class Budget(unittest.TestCase):

    def _flash(self):
        with open(os.path.join(_REF, "deepseek-v4-flash", "config.json")) as fh:
            return types.SimpleNamespace(**json.load(fh))

    def test_a_flash_token_costs_6880_bytes_with_planes(self):
        """The server keeps the HCA accumulators per request slot (#954), so the
        config estimate no longer prices them per block: 20 HCA layers x (m, l, acc)
        x 512 fp32 = 122,880 B a block, 960 B a token, off each figure below.
        Per block they would cost 54,392 / 10,360 (the pre-#954 numbers).

        W6: with window planes the CSA
        state (``state_r4`` 21 x 6 x 512 x 4 = 258,048 B a block) and the indexer's
        (``index_state`` 21 x 6 x 128 x 4 = 64,512 B) move to the planes: 2,520 B a
        token, so 9,400 -> 6,880. ``TND_V4_STATE_PLANES=0`` (the A/B override) keeps
        9,400. The fused writers are patched away so the CPU-only rule applies on
        any host (`state_planes_engaged`)."""
        from tnd.models import deepseek_v4_paged_window as pw
        from tnd.models.deepseek_v4_runner import (
            v4_kv_bytes_per_block_from_config, v4_request_ring_bytes_from_config)
        cfg = self._flash()
        state = 258_048 + 64_512
        self.assertEqual(state, 2_520 * BS)
        base = {"TND_V4_MTP": "0", "TND_V4_WINDOW_FP8": "0", "TND_V4_INDEX_DG": "0"}
        with mock.patch.object(pw, "fused_ring_writers", lambda: ""):
            with mock.patch.dict(os.environ, dict(base, TND_V4_WINDOW_PLANES="0")):
                self.assertEqual(v4_kv_bytes_per_block_from_config(cfg, BS), 53_432 * BS)
            with mock.patch.dict(os.environ, dict(base, TND_V4_WINDOW_PLANES="1",
                                                  TND_V4_STATE_PLANES="0")):
                self.assertEqual(v4_kv_bytes_per_block_from_config(cfg, BS), 9_400 * BS)
            with mock.patch.dict(os.environ, dict(base, TND_V4_WINDOW_PLANES="1")):
                os.environ.pop("TND_V4_STATE_PLANES", None)
                self.assertEqual(v4_kv_bytes_per_block_from_config(cfg, BS), 6_880 * BS)
                self.assertEqual(9_400 * BS - 6_880 * BS, state)
                # the model's formats (TND_KV_STORAGE=model, plan-2026-11-17 S2): indexer
                # keys MXFP4, 21 x 32 x 68 = 45,696 B in place of 172,032; entries in FP8
                # pages, 21 x 19,008 + 20 x 1,152 = 422,208 B in place of 708,608
                with mock.patch.dict(os.environ, {"TND_KV_STORAGE": "model",
                                                  "TND_KV_STORAGE_LANES": "index_keys"}):
                    self.assertEqual(v4_kv_bytes_per_block_from_config(cfg, BS),
                                     8_413 * BS - state)
                with mock.patch.dict(os.environ, {"TND_KV_STORAGE": "model"}):
                    self.assertEqual(v4_kv_bytes_per_block_from_config(cfg, BS),
                                     6_880 * BS - (172_032 - 45_696) - (708_608 - 422_208))
        # with a fused writer present the state stays per block (S3 not landed)
        with mock.patch.object(pw, "fused_ring_writers", lambda: "compressor_feed"):
            with mock.patch.dict(os.environ, dict(base, TND_V4_WINDOW_PLANES="1")):
                os.environ.pop("TND_V4_STATE_PLANES", None)
                self.assertEqual(v4_kv_bytes_per_block_from_config(cfg, BS), 9_400 * BS)
        # what left the blocks is a fixed store per request slot (two banks + the trash slot)
        self.assertEqual(v4_request_ring_bytes_from_config(cfg, 1), 2 * 2 * 122_880)

    def test_the_plane_store_on_the_flash_shape(self):
        from tnd.models import deepseek_v4_paged_window as pw
        from tnd.models.deepseek_v4_paged_window import plane_pool_bytes, plane_state_bytes
        from tnd.models.deepseek_v4_runner import v4_cache_spec_from_config
        # 43 layers + the MTP row, bf16 rows of 512: 5.77 MB a plane
        self.assertEqual(plane_pool_bytes(1, 0, BS, 44, 1024), (BS + 1) * 44 * 1024)
        seqs = 256
        P, K = 6 * seqs, 8192 // BS + 1
        self.assertEqual(plane_pool_bytes(P, K, BS, 44, 1024), ((P + K) * BS + 1) * 44 * 1024)
        # W6: the CSA state rides on every plane, the trash row included: 322,560 B a plane
        with mock.patch.object(pw, "fused_ring_writers", lambda: ""), \
                mock.patch.dict(os.environ, {"TND_V4_WINDOW_PLANES": "1", "TND_V4_MTP": "0"}):
            os.environ.pop("TND_V4_STATE_PLANES", None)
            spec = v4_cache_spec_from_config(self._flash(), BS)
        state = [ln for ln in spec.lanes if ln.space == "planes" and ln.ratio == 0]
        self.assertEqual(sorted(ln.name for ln in state), ["index_state", "state_r4"])
        self.assertEqual(plane_state_bytes(state, BS), 322_560)
        self.assertEqual(plane_pool_bytes(P, K, BS, 44, 1024, state_lanes=state)
                         - plane_pool_bytes(P, K, BS, 44, 1024), (P + K + 1) * 322_560)

    def test_the_model_drops_the_window_and_reserves_the_planes(self):
        """W6 on: the CSA state (``state_r4`` + ``index_state``, 3 x coff fp32 rows per
        layer) leaves the block too and joins the reserve, ``planes + stages + 1`` rows
        of it, which is exactly what the two plane-addressed arenas allocate."""
        for state in (False, True):
            with self.subTest(state=state):
                m = _model()
                full = m.kv_bytes_per_block(BS)
                # without planes V4 declares no reserve (tests/test_v4_prefill_reserve.py)
                self.assertFalse(hasattr(m, "prefill_reserve_bytes"))
                m = _model(PLANES, state)
                rows, row_bytes = len(m.stack.blocks), m._window_row_bytes(CFG["head_dim"])
                n4, coff, idx = m.stack.ratio_counts[4], 2, CFG["index_head_dim"]
                per_plane = n4 * 3 * coff * (CFG["head_dim"] + idx) * 4 if state else 0
                self.assertEqual(m.kv_bytes_per_block(BS),
                                 full - rows * BS * row_bytes - per_plane)
                self.assertEqual(m.prefill_reserve_bytes(4096),
                                 ((PLANES + STAGES) * BS + 1) * rows * row_bytes
                                 + (PLANES + STAGES + 1) * per_plane)
                m._window(_Cache(), "cpu", torch.bfloat16)       # the budget prices bf16 rows
                state_bytes = sum(3 * c.m.numel() * c.m.element_size()
                                  for c in m._comps.values() if c.plane_of is not None)
                self.assertEqual(state_bytes, (PLANES + STAGES + 1) * per_plane)
                self.assertEqual(m._win.nbytes() + state_bytes, m.prefill_reserve_bytes(4096))


class ServeConfig(unittest.TestCase):

    def _args(self, d, block_size=BS, seqs=16, tokens=8192):
        return types.SimpleNamespace(model=d, model_revision=None, max_num_seqs=seqs,
                                     block_size=block_size, max_num_batched_tokens=tokens)

    def _dir(self, raw):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "config.json"), "w") as fh:
            json.dump(raw, fh)
        return d

    def test_the_pool_is_sized_and_published(self):
        from tnd.serve import _v4_window_planes
        with open(os.path.join(_REF, "deepseek-v4-flash", "config.json")) as fh:
            d = self._dir(json.load(fh))
        keys = ("TND_WINDOW_PLANES", "TND_WINDOW_PLANE_TOKENS", "TND_V4_WINDOW_STAGE_PLANES")
        clean = {k: "" for k in keys}
        with mock.patch.dict(os.environ, dict(clean, TND_V4_WINDOW_PLANES="0")):
            for k in keys:
                os.environ.pop(k)
            self.assertEqual(_v4_window_planes(self._args(d)), 0)
            for k in keys:
                self.assertNotIn(k, os.environ)
        with mock.patch.dict(os.environ, dict(clean, TND_V4_WINDOW_PLANES="1")):
            self.assertEqual(_v4_window_planes(self._args(d)), 4 * 16 + 32)
            self.assertEqual(os.environ["TND_WINDOW_PLANES"], "96")
            self.assertEqual(os.environ["TND_WINDOW_PLANE_TOKENS"], str(BS))
            self.assertEqual(os.environ["TND_V4_WINDOW_STAGE_PLANES"], str(8192 // BS + 1))
        with mock.patch.dict(os.environ, dict(clean, TND_V4_WINDOW_PLANES="1",
                                              TND_V4_WINDOW_PLANES_CACHED="0")):
            self.assertEqual(_v4_window_planes(self._args(d)), 64)
        with mock.patch.dict(os.environ, dict(clean, TND_V4_WINDOW_PLANES="1")):
            with self.assertRaises(SystemExit):
                _v4_window_planes(self._args(d, block_size=256))

    def test_other_checkpoints_are_ignored(self):
        from tnd.serve import _v4_window_planes
        d = self._dir({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
        with mock.patch.dict(os.environ, {"TND_V4_WINDOW_PLANES": "1"}):
            self.assertEqual(_v4_window_planes(self._args(d)), 0)


class RunnerBind(unittest.TestCase):

    def _runner(self, model):
        from tnd.model_runner import GenerationModelRunner
        r = GenerationModelRunner.__new__(GenerationModelRunner)
        r.device = torch.device("cpu")
        r.model = model
        return r

    def _batch(self):
        return {"num_reqs": 2, "num_tokens": 3,
                "block_table": np.array([[3, 5], [9, 0], [1, 1]], dtype=np.int32),
                "window_plane_table": np.array([[7, 8], [-1, -1], [4, 4]], dtype=np.int32),
                "slot_mapping": np.array([5 * BS + 2, 9 * BS, 9 * BS + 1, 77], dtype=np.int64),
                "seq_lens": np.array([131, 2, 9], dtype=np.int32)}

    def test_a_model_that_binds_itself_is_bound_once_per_step(self):
        calls = []
        model = types.SimpleNamespace(
            uses_window_planes=True,
            bind_window_planes=lambda *a, **k: calls.append((a, k)))
        r = self._runner(model)
        r._bind_window_planes(self._batch())
        (bt, pt, sm), kw = calls[0]
        self.assertEqual(bt.tolist(), [[3, 5], [9, 0]])
        self.assertEqual(pt.tolist(), [[7, 8], [-1, -1]])
        self.assertEqual(sm.tolist(), [5 * BS + 2, 9 * BS, 9 * BS + 1])
        self.assertEqual(kw, {"max_seq_len": 131})
        # it gets no keyword: the step is already bound
        self.assertEqual(r._window_plane_kwarg(self._batch(), 2), {})
        # a step with no table binds an empty map
        r._bind_window_planes({"num_reqs": 1})
        self.assertEqual(calls[1], ((None, None), {}))

    def test_rdma_kv_transfer_is_refused(self):
        r = self._runner(types.SimpleNamespace(uses_window_planes=True,
                                               bind_window_planes=lambda *a, **k: None))
        with mock.patch("tnd.kv_cache.rdma_enabled", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "RDMA"):
                r._register_kv_for_rdma()
        with mock.patch("tnd.kv_cache.rdma_enabled", return_value=False):
            r._register_kv_for_rdma()                 # no RDMA: nothing to refuse

    def test_other_models_are_untouched(self):
        r = self._runner(types.SimpleNamespace())
        r._bind_window_planes(self._batch())        # no attribute: nothing to call
        # V4.1 reads the table as a keyword, as before
        r.model = types.SimpleNamespace(uses_window_planes=True)
        got = r._window_plane_kwarg(self._batch(), 2)["window_plane_table"]
        self.assertEqual(got.tolist(), [[7, 8], [-1, -1]])
        # a planes-capable model with planes off is not bound
        calls = []
        r.model = types.SimpleNamespace(uses_window_planes=False,
                                        bind_window_planes=lambda *a, **k: calls.append(a))
        r._bind_window_planes(self._batch())
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
