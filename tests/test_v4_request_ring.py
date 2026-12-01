"""The HCA accumulators per request: a slot keyed by the engine's request slot.

An HCA (ratio 128) window never straddles a block, so a block's HCA ring held
nothing at every block end and still cost 960 B/token on DeepSeek-V4-Flash. A
model that was told its request slots (`set_spec_slot_space`, which the model
runner always calls) keeps the one open HCA entry of a sequence in that
request's slot instead, and `bind_request_slots` points the blocks a step
writes at the slot before the step runs.

Moving the state must not change one logit. Every test here runs the same
steps through two models built from the same seed -- one with the ring per
block (no slot space), one with the ring per request -- and compares them
with ``torch.equal``; the tests of the slot itself read the ring through the
bound address.

Run: ``python -m pytest tests/test_v4_request_ring.py -q``
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import numpy as np                                                       # noqa: E402
import torch                                                             # noqa: E402

from tnd.models.deepseek_v4_runner import (                              # noqa: E402
    V4ForCausalLM, v4_kv_bytes_per_block)

RATIOS = [0, 0, 4, 128, 0]
NL, DIM, HD, VOCAB, WIN, BS = 4, 64, 32, 64, 8, 128
SLOTS = 6                       # request slots the engine would have (max_num_seqs)
TOL = 2e-4                      # the parity tolerance of tests/test_v4_prefix_cache.py

CFG = dict(
    architectures=["DeepseekV4ForCausalLM"],
    compress_ratios=RATIOS, num_hidden_layers=NL, hidden_size=DIM,
    num_attention_heads=4, head_dim=HD, qk_rope_head_dim=8, q_lora_rank=32,
    o_lora_rank=8, o_groups=2, sliding_window=WIN, vocab_size=VOCAB,
    rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=512, n_routed_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=64, num_hash_layers=0,
    n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
    swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6,
    hc_eps=1e-6, num_nextn_predict_layers=0,
)


class _Cache:
    num_blocks, block_size = 32, BS


def _model(ring: bool):
    """``ring``: the model knows its request slots, so its HCA ring is per request."""
    torch.manual_seed(0)
    with mock.patch.dict(os.environ, {"TND_V4_WINDOW_PLANES": "0", "TND_V4_MTP": "0"}):
        m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024, dtype=torch.float32)
    if ring:
        m.set_spec_slot_space(SLOTS)
    return m


def _row(req, tokens, start, blocks):
    """One row of a step: request slot ``req`` feeds ``tokens`` from position
    ``start`` into ``blocks``."""
    return dict(req=req, tokens=tokens, start=start, blocks=blocks)


def _call(m, rows):
    """One step: ``rows`` from `_row`, decode rows first. Binds the rows'
    request slots as the model runner does, then runs the forward. Returns each
    row's last logits."""
    toks, pos, sm, bts = [], [], [], []
    width = max(len(r["blocks"]) for r in rows)
    for r in rows:
        n = len(r["tokens"])
        p = torch.arange(r["start"], r["start"] + n)
        toks.append(torch.tensor(r["tokens"]))
        pos.append(p)
        sm.append(torch.tensor([r["blocks"][q // BS] * BS + q % BS for q in p.tolist()]))
        bts.append(torch.tensor(r["blocks"] + [0] * (width - len(r["blocks"])),
                                dtype=torch.int32))
    lens = [len(r["tokens"]) for r in rows]
    qsl = torch.tensor([0] + np.cumsum(lens).tolist())
    nd = sum(1 for n in lens if n == 1)
    bt = torch.stack(bts)
    m.bind_request_slots(bt.numpy(), np.array([r["req"] for r in rows]),
                         np.array([r["start"] for r in rows]), np.array(lens))
    with torch.no_grad():
        out = m(torch.cat(toks), torch.cat(pos), kv_cache=_Cache(),
                slot_mapping=torch.cat(sm), block_table=bt, query_start_loc=qsl,
                num_decodes=nd, num_prefills=len(rows) - nd,
                max_seq_len=max(r["start"] + len(r["tokens"]) for r in rows))
    return out[qsl[1:] - 1]


def _hca(m):
    return m._comps[128]


def _bank(m, req, bank=0):
    """The (m, l, acc) of request ``req``'s ``bank``, every HCA layer. Bank 0
    holds the accumulator; bank 1 is the batched feed's read copy."""
    c = _hca(m)
    a = 2 * req + bank
    return c.m[:, a].clone(), c.l[:, a].clone(), c.acc[:, a].clone()


def _empty(state) -> bool:
    mm, ll, aa = state
    return bool(torch.isinf(mm).all() and (mm < 0).all() and (ll == 0).all() and (aa == 0).all())


class RingEqualsBlocks(unittest.TestCase):
    """Where the HCA accumulator lives never changes what a step computes."""

    def setUp(self):
        self.g = torch.Generator().manual_seed(23)

    def _tokens(self, n):
        return torch.randint(0, VOCAB, (n,), generator=self.g).tolist()

    def _both(self, script):
        """Run ``script()`` -- a generator of steps, each a list of rows --
        through the per-block model and the per-request model."""
        logs = []
        for ring in (False, True):
            m, got = _model(ring), []
            for rows in script():
                got.append(_call(m, rows))
            logs.append(got)
            self.assertEqual(_hca(m).ring_of is not None, ring)
        self.assertGreater(len(logs[0]), 0)
        for k, (a, b) in enumerate(zip(*logs)):
            self.assertTrue(torch.equal(a, b), f"step {k}: max diff "
                            f"{(a - b).abs().max().item() if a.shape == b.shape else a.shape}")

    def _two_requests(self):
        """Two requests through chunks that start and end mid-block and cross
        block ends, mixed steps, then decode over an HCA block end."""
        a, b = self._tokens(300), self._tokens(200)
        A, B = [3, 5, 8, 2], [9, 11, 12]

        def script():
            yield [_row(0, a[:100], 0, A)]
            yield [_row(0, a[100:228], 100, A), _row(1, b[:140], 0, B)]
            yield [_row(0, a[228:300], 228, A), _row(1, b[140:200], 140, B)]
            for k in range(100):                # request 0 crosses 384, request 1 crosses 256
                yield [_row(0, [(7 * k + 1) % VOCAB], 300 + k, A),
                       _row(1, [(5 * k + 2) % VOCAB], 200 + k, B)]
        return script

    def test_chunks_mixed_steps_and_decode_across_block_ends(self):
        self._both(self._two_requests())

    def test_a_row_that_sits_out_a_batch_continues_from_its_slot(self):
        """A row left out of a step finds its accumulator where it left it."""
        a, b = self._tokens(70), self._tokens(90)
        A, B = [4, 6], [7, 10]

        def script():
            yield [_row(0, a, 0, A), _row(1, b, 0, B)]
            for k in range(80):                 # both cross position 128
                rows = [_row(0, [(3 * k + 1) % VOCAB], 70 + k, A)]
                if k % 3:                       # request 1 sits out every third step
                    rows.append(_row(1, [(11 * k + 5) % VOCAB], 90 + k - (k + 2) // 3, B))
                yield rows
        self._both(script)

    def test_a_reused_slot_serves_a_new_request(self):
        """Request index 0 finishes mid-block and a new request takes the index
        with other blocks, from position 0 and from a cached prefix's end."""
        a, b, c = self._tokens(190), self._tokens(150), self._tokens(60)
        A, B, C = [3, 5], [8, 2], [3, 9]       # C reuses block 3 as a cached first block

        def script():
            yield [_row(0, a, 0, A)]
            yield [_row(0, [1], 190, A)]
            yield [_row(0, b, 0, B)]                 # a new owner of index 0
            yield [_row(0, [2], 150, B)]
            # index 0 again: a request whose first block (3) is a cache hit
            yield [_row(0, c, 128, C)]
            yield [_row(0, [3], 188, C)]
        self._both(script)


    def test_a_cancelled_twin_whose_slot_is_reused_leaves_the_other_alone(self):
        """Two requests replay the same 64 tokens after a full cache hit, each
        into a block of its own (the scheduler never lets two requests write
        one block). One is cancelled and an unrelated request takes its slot;
        the survivor then finishes the block and must find its own open entry."""
        ids, other = self._tokens(128), self._tokens(40)
        A, B, C = [3, 8], [4, 9], [5, 6]

        def twins():
            yield [_row(0, ids[:64], 0, A), _row(1, ids[:64], 0, B)]
            yield [_row(1, other, 0, C)]             # slot 1: a new request
            yield [_row(0, ids[64:], 64, A), _row(1, [7], 40, C)]
            yield [_row(0, [5], 128, A)]
        self._both(twins)

        def alone():
            yield [_row(0, ids[:64], 0, A)]
            yield [_row(0, ids[64:], 64, A)]
            yield [_row(0, [5], 128, A)]
        runs = []
        for script in (twins, alone):
            m, got = _model(True), []
            for rows in script():
                got.append(_call(m, rows))
            runs.append((got, _hca(m).entries[:, 3, 0].clone()))
        torch.testing.assert_close(runs[0][0][2][0], runs[1][0][1][0], rtol=TOL, atol=TOL)
        torch.testing.assert_close(runs[0][0][3][0], runs[1][0][2][0], rtol=TOL, atol=TOL)
        torch.testing.assert_close(runs[0][1], runs[1][1], rtol=TOL, atol=TOL,
                                   msg="the HCA entry of the survivor's block")


class TheSlot(unittest.TestCase):
    """What a request's slot holds, read through the bound address."""

    def setUp(self):
        self.g = torch.Generator().manual_seed(29)

    def _tokens(self, n):
        return torch.randint(0, VOCAB, (n,), generator=self.g).tolist()

    def test_an_hca_chunk_split_mid_block_equals_the_one_shot_prefill(self):
        """The open HCA entry crosses the chunk boundary in the slot."""
        ids, blocks = self._tokens(330), [3, 5, 8]
        logits, states = [], []
        for cuts in ([330], [70, 200, 330], [129, 255, 330]):
            m, lo = _model(True), 0
            for hi in cuts:
                out = _call(m, [_row(2, ids[lo:hi], lo, blocks)])
                lo = hi
            nxt = _call(m, [_row(2, [5], 330, blocks)])
            logits.append((out, nxt))
            states.append(_bank(m, 2))
        for (out, nxt), st in zip(logits[1:], states[1:]):
            torch.testing.assert_close(out, logits[0][0], rtol=TOL, atol=TOL)
            torch.testing.assert_close(nxt, logits[0][1], rtol=TOL, atol=TOL)
            for got, want in zip(st, states[0]):
                torch.testing.assert_close(got, want, rtol=TOL, atol=TOL)
        self.assertFalse(_empty(states[0]), "position 331 is mid-window: the entry is open")

    def test_a_new_request_finds_its_slot_empty(self):
        """A slot reused after its request finished carries nothing over."""
        m = _model(True)
        _call(m, [_row(1, self._tokens(200), 0, [3, 5])])
        _call(m, [_row(1, [4], 200, [3, 5])])
        self.assertFalse(_empty(_bank(m, 1)), "the first request left state")

        seen = {}
        real = m.stack.prefill_paged

        def spy(*a, **k):
            seen["banks"] = (_bank(m, 1, 0), _bank(m, 1, 1))
            return real(*a, **k)
        with mock.patch.object(m.stack, "prefill_paged", spy):
            _call(m, [_row(1, self._tokens(40), 0, [9])])
        self.assertTrue(_empty(seen["banks"][0]) and _empty(seen["banks"][1]),
                        "the new request's forward started from a used slot")

    def test_rows_nobody_bound_write_the_trash_slot(self):
        """A pad row owns no slot, and a forward nobody bound (a warm-up) must
        not touch a request's state."""
        m = _model(True)
        _call(m, [_row(0, self._tokens(50), 0, [4])])
        c = _hca(m)
        live = (c.m[:, :c.ring_trash].clone(), c.l[:, :c.ring_trash].clone(),
                c.acc[:, :c.ring_trash].clone())
        ids = self._tokens(30)
        with torch.no_grad():                    # no bind: blocks 20 and 21 map to trash
            m(torch.tensor(ids), torch.arange(30), kv_cache=_Cache(),
              slot_mapping=torch.arange(30) + 20 * BS,
              block_table=torch.tensor([[20, 21]], dtype=torch.int32),
              query_start_loc=torch.tensor([0, 30]), num_prefills=1, max_seq_len=30)
        m.bind_request_slots(np.array([[20, 21]]), np.array([-1]), np.array([0]),
                             np.array([30]))
        for x, y in zip(live, (c.m[:, :c.ring_trash], c.l[:, :c.ring_trash],
                               c.acc[:, :c.ring_trash])):
            self.assertTrue(torch.equal(x, y))
        self.assertTrue(bool((c.ring_of[torch.tensor([20, 21])] == c.ring_trash).all()))


class SpeculativeStepsOnTheRing(unittest.TestCase):
    """MTP verify steps with the HCA accumulator per request: drafts accepted
    and drafts rejected, across position 128, give the tokens of plain greedy
    decoding on the per-block model."""

    SLOT = 2

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, _HERE)
        import test_v4_mtp_spec as T
        cls.T = T
        torch.manual_seed(3)
        cls.prompt = torch.randint(0, T.VOCAB, (10,)).tolist()
        cls.n_new = 135                 # past position 128: an HCA close and a block edge
        with torch.no_grad():
            cls.truth = T.greedy_chain(T.mtp_model(), cls.prompt, cls.n_new)

    def _step(self, m, toks, p, **kw):
        T, n = self.T, len(toks)
        m.bind_request_slots(T.BT.numpy(), np.array([self.SLOT]), np.array([p]), np.array([n]))
        pos = torch.arange(p, p + n)
        return m(torch.tensor(toks), pos, kv_cache=T._Cache(),
                 slot_mapping=torch.tensor([T._slot(int(q)) for q in pos]), block_table=T.BT,
                 query_start_loc=torch.tensor([0, n]), spec_slots=torch.tensor([self.SLOT]), **kw)

    def _chain(self, force):
        T = self.T
        m = T.mtp_model()
        m.set_spec_slot_space(SLOTS)
        with torch.no_grad():
            logits = self._step(m, self.prompt, 0, num_prefills=1)
            self.assertTrue(any(c.ring_of is not None for r, c in m._comps.items() if r != "index"),
                            "no HCA layer keeps its accumulator per request")
            toks, p, accepts, steps = [int(logits[-1].argmax())], len(self.prompt), 0, 0
            while len(toks) < self.n_new + 1:
                if force is not None:
                    true_next = self.truth[len(toks)] if len(toks) < len(self.truth) else 0
                    m._spec_draft[self.SLOT] = (true_next if force == "right"
                                                else (true_next + 1) % T.VOCAB)
                out = self._step(m, [toks[-1], 0], p, num_prefills=1, num_decodes=0,
                                 max_seq_len=p + 2, spec_verify_mask=torch.tensor([True]),
                                 num_verify=1)
                d = int(m.take_spec_drafts()[0])
                a1, a2 = int(out[0].argmax()), int(out[1].argmax())
                steps += 1
                if a1 == d:
                    toks += [d, a2]
                    p += 2
                    accepts += 1
                else:
                    toks.append(a1)
                    p += 1
        n = self.n_new + 1
        self.assertEqual(self.truth[:n], toks[:n],
                         f"speculative tokens differ from plain greedy (force={force})")
        return accepts, steps

    def test_the_models_own_drafts(self):
        accepts, steps = self._chain(None)
        self.assertGreater(steps, 0)

    def test_every_draft_accepted(self):
        accepts, steps = self._chain("right")
        self.assertEqual(accepts, steps, "a correct draft must be accepted")

    def test_every_draft_rejected(self):
        accepts, steps = self._chain("wrong")
        self.assertEqual(0, accepts)
        self.assertEqual(self.n_new, steps)


class Budget(unittest.TestCase):
    """The block pool no longer pays for HCA accumulators."""

    def test_the_arenas_per_block_match_the_formula(self):
        m = _model(True)
        m._window(_Cache(), "cpu", torch.bfloat16)      # the formula prices bf16 arenas
        nb = _Cache.num_blocks + 1
        window = sum((t.numel() - t.shape[0] * t.shape[2]) * t.element_size()
                     for t in (m._win.arenas() if hasattr(m._win, "arenas") else [m._win.pool]))
        per_block = window + sum(
            t.numel() * t.element_size()
            for r, c in m._comps.items() if r != "index"
            for t in ((c.entries,) if c.ring_of is not None else (c.m, c.l, c.acc, c.entries)))
        lane = m._comps["index"]
        per_block += sum(t.numel() * t.element_size()
                         for t in (lane.m, lane.l, lane.acc, lane.entries))
        self.assertEqual(0, per_block % nb)
        self.assertEqual(per_block // nb, m.kv_bytes_per_block(BS))
        c = _hca(m)
        self.assertEqual(tuple(c.m.shape), (c.n_layers, 2 * (SLOTS + 1), 1, HD))

    def test_v4_flash_drops_122880_bytes_a_block(self):
        """V4-Flash geometry: 20 HCA layers x (m, l, acc) x 512 fp32 = 122,880 B
        of a block, 960 B/token at block size 128."""
        kw = dict(n_window_rows=0, window_row_bytes=0, head_dim=512,
                  ratio_counts={0: 2, 4: 21, 128: 20}, index_head_dims={4: 128})
        with_ring = v4_kv_bytes_per_block(128, hca_state_in_blocks=True, **kw)
        without = v4_kv_bytes_per_block(128, **kw)
        self.assertEqual(with_ring, 1_326_080)
        self.assertEqual(without, 1_203_200)
        self.assertEqual((with_ring - without) // 128, 960)


class ThePoolIsSizedAfterTheSlotSpace(unittest.TestCase):
    """`BaseModelRunner.__init__` reads the model's bytes per block before the
    runner declares the slot space. The served pool (`_measure_memory`) must be
    sized at the per-request cost, or the 960 B/token never reach the pool."""

    def _runner(self, m):
        from tnd.model_runner import GenerationModelRunner
        r = GenerationModelRunner.__new__(GenerationModelRunner)
        r.model, r.max_batch_size = m, SLOTS
        # what BaseModelRunner.__init__ stored: the cost before the slot space
        r._kvb = types.SimpleNamespace(block_size=BS,
                                       arena_bytes_per_block=m.kv_bytes_per_block(BS))
        return r

    def test_declaring_the_slot_space_reprices_the_block(self):
        m = _model(False)
        before = m.kv_bytes_per_block(BS)
        r = self._runner(m)
        r._declare_slot_space()
        self.assertEqual(r._kvb.arena_bytes_per_block, m.kv_bytes_per_block(BS))
        self.assertLess(r._kvb.arena_bytes_per_block, before)

    def test_a_runner_without_a_reported_cost_is_left_alone(self):
        m = _model(False)
        r = self._runner(m)
        r._kvb.arena_bytes_per_block = None     # a model priced by the dtype formula
        r._declare_slot_space()
        self.assertIsNone(r._kvb.arena_bytes_per_block)


if __name__ == "__main__":
    unittest.main()
