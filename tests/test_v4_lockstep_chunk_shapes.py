"""The served chunk shapes through `V4ForCausalLM._forward_paged_lockstep` (CPU).

2026-10-12, DeepSeek-V4-Flash served on a B300 (a benchmark run:
TND_V4_CHUNK_ROAD=prefill, TND_MAX_PREFILL_SEQS=16, prefix
caching on, EP world 1 so every step is the lockstep forward): six minutes
into the c16 cell a batch of 11 rows raised inside the compressor's batched
chunk feed,

    deepseek_v4_paged_compressor.py:1731 _feed_chunk_batched
        mA, lA, aA = m_w[kk, 0], l_w[kk, 0], acc_w[kk, 0]
    IndexError: index is out of bounds for dimension with size 0

and the process degraded. The row that did it: a chunk of an overlap lane
(CSA ratio 4) that starts mid-window, has fewer rows than one full window
after the head (``r <= s < 2r - p % r``, a 4-6 token chunk) and crosses a
block boundary. `tests/test_v4_chunk_feed_batched.py` pins the arithmetic;
this file drives the shapes the served scheduler makes through the real
runner route, with the real attention and arenas (the CPU twin of
`tests/test_v4_chunk_prefill_road.py`), several rows per step as the
lockstep forward runs them:

  (a) a prefix-cache hit followed by a chunk: a row whose block row begins
      with a block another prompt filled, starting at the cached boundary;
  (b) a chunk that starts mid-block and ends inside the same block;
  (c) a final chunk of 1 token (a 1-token row: the lockstep's decode form);
  (d) a row that waited a step before its next chunk (the admission cap);
  (e) THE CRASH SHAPE: a 4-token chunk at position 125 of a 128-block.

Every row's logits and arenas equal the unchunked prefill of the same
prompt, on both roads (`TND_V4_CHUNK_ROAD=prefill` and ``decode``) and both
feed forms (`TND_V4_CHUNK_FEED_BATCHED=1` and ``0``, the serial reference).
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

from tnd._ep_runner import EpLockstepPlan  # noqa: E402
from tnd.models.deepseek_v4_attention import V4Attention  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402
from tnd.models.deepseek_v4_stack import V4LayerStack  # noqa: E402

# The tiny V4 config of the lever-3 test file (`tests/test_v4_chunk_prefill_road.py`
# on `perf/v4-four-levers`), inlined so this file stands alone on develop, where
# the chunk road and its test do not exist yet.
VOCAB = 64
CFG = dict(
    architectures=["DeepseekV4ForCausalLM"],
    compress_ratios=[0, 4, 128, 4, 0], num_hidden_layers=4,
    hidden_size=64, num_attention_heads=4, head_dim=32, qk_rope_head_dim=8,
    q_lora_rank=32, o_lora_rank=8, o_groups=2, sliding_window=8,
    vocab_size=VOCAB, rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=2,
    n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
    num_hash_layers=1, n_shared_experts=1, scoring_func="sqrtsoftplus",
    routed_scaling_factor=1.5, swiglu_limit=10.0, hc_mult=4,
    hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
    num_nextn_predict_layers=1,
)
BS = 128
HAS_CHUNK_ROAD = hasattr(V4Attention, "_chunk_attend")

TOL = dict(rtol=1e-4, atol=1e-4)


class _Cache:
    num_blocks, block_size = 16, BS


def _model():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512,
                         dtype=torch.float32)


class _FakeMoE:
    """What `_forward_paged_lockstep` touches on an EP-attached MoE: the pad
    target it sets and the dummy dispatches it owes. The toy blocks' real
    MoE layers run their ordinary (non-EP) forward."""

    def __init__(self):
        self._ep_dispatcher = types.SimpleNamespace()      # no max_tokens: T_pad = T
        self._ep_pad_rows = None
        self.dummies = 0

    def ep_dummy_dispatch(self):
        self.dummies += 1


def _lockstep(m):
    fakes = [_FakeMoE()]
    m._ep_moes = lambda: fakes
    return fakes


class _Seq:
    def __init__(self, name, tokens):
        self.name, self.tokens = name, tokens


def _step(m, rows, bts):
    """One lockstep forward. ``rows`` = [(seq, lo, hi)]: tokens ``lo..hi-1`` of
    each sequence, all in one batch; ``bts[seq.name]`` is its block-table row."""
    toks, pos, slots, qsl = [], [], [], [0]
    for seq, lo, hi in rows:
        p = torch.arange(lo, hi)
        toks.append(torch.tensor(seq.tokens[lo:hi]))
        pos.append(p)
        slots.append(bts[seq.name][p // BS] * BS + p % BS)
        qsl.append(qsl[-1] + (hi - lo))
    bt = torch.stack([bts[seq.name] for seq, _, _ in rows])
    T = qsl[-1]
    lens = [hi - lo for _, lo, hi in rows]
    plan = EpLockstepPlan(T, sum(1 for n in lens if n > 1),
                          any(n == 1 for n in lens), True, frozenset())
    m.set_ep_lockstep(plan)
    with torch.no_grad():
        out = m(torch.cat(toks), torch.cat(pos), kv_cache=_Cache(),
                slot_mapping=torch.cat(slots), block_table=bt,
                query_start_loc=torch.tensor(qsl), num_prefills=len(rows))
    # the row the sampler reads per chunk (its last), at its prompt position;
    # chunk 2+ heads only that row (`last_only`), as the plain path does
    return {seq.name: (out[qsl[i + 1] - 1:qsl[i + 1]], hi - 1)
            for i, (seq, _, hi) in enumerate(rows)}


def _arenas(m, bt, n_tok):
    """Window slots, both compressors' entries and the indexer keys of one
    sequence whose block row is ``bt``."""
    out = {}
    win = m._win
    pos = torch.arange(n_tok)
    slots = bt[pos // BS] * BS + pos % BS
    for li in range(win.pool.shape[0]):
        out[f"window[{li}]"] = win.read_slots(li, slots).clone()
    for r, comp in m._comps.items():
        if r == "index":
            continue
        n_ent = n_tok // r
        for row in range(comp.entries.shape[0]):
            out[f"comp{r}[{row}]"] = comp.read_entries(row, bt, n_ent).clone()
        lane = comp.indexer_lane
        if lane is not None:
            for row in range(lane.entries.shape[0]):
                out[f"index{r}[{row}]"] = lane.read_entries(row, bt, n_ent).clone()
    ic = m._comps.get("index")
    if ic is not None:
        n_ent = n_tok // ic.ratio
        for row in range(ic.entries.shape[0]):
            out[f"index[{row}]"] = ic.read_entries(row, bt, n_ent).clone()
    return out


def _pad_bt(blocks, cols=3):
    return torch.tensor(blocks + [0] * (cols - len(blocks)))


# The prompts. C's first block is the cached prefix B shares: B's tokens are
# C's first 128 followed by 100 of its own, and B's block row begins with C's
# first block (the prefix-cache hit, shape (a)).
N_A, N_C, N_B_OWN = 300, 200, 100
BT = {"A": _pad_bt([1, 2, 3]), "C": _pad_bt([4, 5]), "B": _pad_bt([4, 6])}


def _prompts():
    torch.manual_seed(3)
    a = torch.randint(0, VOCAB, (N_A,)).tolist()
    c = torch.randint(0, VOCAB, (N_C,)).tolist()
    b = c[:BS] + torch.randint(0, VOCAB, (N_B_OWN,)).tolist()
    return _Seq("A", a), _Seq("B", b), _Seq("C", c)


def _truth(seq):
    """One unchunked prefill of ``seq`` on a fresh model: logits and arenas."""
    m = _model()
    n = len(seq.tokens)
    pos = torch.arange(n)
    bt = _pad_bt([1, 2, 3])
    with torch.no_grad():
        out = m(torch.tensor(seq.tokens), pos, kv_cache=_Cache(),
                slot_mapping=bt[pos // BS] * BS + pos % BS, block_table=bt.view(1, -1),
                query_start_loc=torch.tensor([0, n]), num_prefills=1)
    return out, _arenas(m, bt, n)


# The five served steps. Each row is (prompt, lo, hi).
def _steps(A, B, C):
    return [
        # 1: two first chunks
        [(A, 0, 125), (C, 0, 128)],
        # 2: (e) THE CRASH SHAPE, A's 4-token chunk at 125 across the block
        #    end; (a) B starts at the cached boundary; C's 2-token chunk at a
        #    block start
        [(A, 125, 129), (B, 128, 133), (C, 128, 130)],
        # 3: A and B carry on; C waits (d)
        [(A, 129, 299), (B, 133, 228)],
        # 4: (c) A's final 1-token chunk; (b) C mid-block to mid-block, after
        #    waiting
        [(A, 299, 300), (C, 130, 135)],
        # 5: C's rest
        [(C, 135, 200)],
    ]


def _served(road, batched):
    """Run the steps. Returns (model, per-prompt logits, fakes, chunk-road
    calls, decode-road chunk calls, lockstep calls)."""
    A, B, C = _prompts()
    m = _model()
    fakes = _lockstep(m)
    env = {"TND_V4_CHUNK_ROAD": road,
           "TND_V4_CHUNK_FEED_BATCHED": "1" if batched else "0"}
    got = {"A": [], "B": [], "C": []}
    # `_chunk_attend` is lever 3's prefill road (`perf/v4-four-levers`); on a
    # tree without it every chunk takes the decode road and this patch is a no-op.
    road_target = V4Attention if HAS_CHUNK_ROAD else types.SimpleNamespace(_chunk_attend=lambda *a, **k: None)
    with mock.patch.dict(os.environ, env), \
            mock.patch.object(road_target, "_chunk_attend",
                              wraps=road_target._chunk_attend, autospec=HAS_CHUNK_ROAD) as road_calls, \
            mock.patch.object(V4LayerStack, "decode_step_paged",
                              wraps=V4LayerStack.decode_step_paged, autospec=True) as dec, \
            mock.patch.object(V4ForCausalLM, "_forward_paged_lockstep",
                              wraps=V4ForCausalLM._forward_paged_lockstep,
                              autospec=True) as lock:
        for rows in _steps(A, B, C):
            for name, lg in _step(m, rows, BT).items():
                got[name].append(lg)
    chunk_dec = sum(1 for c in dec.call_args_list
                    if c.kwargs.get("chunk_start") is not None)
    got = {k: (torch.cat([r for r, _ in v], 0), [p for _, p in v]) for k, v in got.items()}
    return (m, got, fakes,
            road_calls.call_count, chunk_dec, lock.call_count)


class LockstepChunkShapesTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.prompts = {s.name: s for s in _prompts()}
        cls.truth = {name: _truth(s) for name, s in cls.prompts.items()}

    def _check(self, road, batched):
        m, got, fakes, road_calls, chunk_dec, lock_calls = _served(road, batched)
        self.assertEqual(lock_calls, 5, "every step must run the lockstep forward")
        self.assertIsNone(fakes[0]._ep_pad_rows, "the pad target is cleared after the step")
        for name, seq in self.prompts.items():
            want, want_arenas = self.truth[name]
            # Logits: each chunk's last row, the one the sampler reads, against
            # the unchunked prefill at the same position (B's first block came
            # from the cache, so its chunks start at 128). Every other row is
            # checked through the arenas below.
            rows, at = got[name]
            torch.testing.assert_close(
                rows, want[at], **TOL,
                msg=lambda s: f"{name} logits ({road}, batched={batched}): {s}")
            arenas = _arenas(m, BT[name], len(seq.tokens))
            self.assertEqual(set(arenas), set(want_arenas))
            for k in want_arenas:
                torch.testing.assert_close(
                    arenas[k], want_arenas[k], **TOL,
                    msg=lambda s: f"{name} arena {k} ({road}, batched={batched}): {s}")
        if road == "prefill" and HAS_CHUNK_ROAD:
            self.assertGreater(road_calls, 0, "chunk 2+ did not take the prefill road")
            self.assertEqual(chunk_dec, 0, "chunk 2+ still ran the decode road's chunk form")
        else:
            self.assertEqual(road_calls, 0)
            self.assertGreater(chunk_dec, 0)

    @unittest.skipUnless(HAS_CHUNK_ROAD, "lever 3's prefill road is not in this tree")
    def test_prefill_road_batched_feed(self):
        self._check("prefill", True)

    @unittest.skipUnless(HAS_CHUNK_ROAD, "lever 3's prefill road is not in this tree")
    def test_prefill_road_serial_feed(self):
        self._check("prefill", False)

    def test_decode_road_batched_feed(self):
        self._check("decode", True)

    def test_decode_road_serial_feed(self):
        self._check("decode", False)


if __name__ == "__main__":
    unittest.main()
