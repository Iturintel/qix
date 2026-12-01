"""gpt-oss at long range: does a token planted thousands of positions back reach the last logits?

The question: on 1x H100 gpt-oss-120b
passed about 65 % of the benchmark's recall probes. A probe plants an 8-digit number in the session
and asks for it up to 75,000 tokens later. Only the full-attention layers can read that far, and
every turn after the first starts from a prefix-cache hit whose window ring is empty.

This file answers the part a CPU can answer. A random-weight model shaped like gpt-oss (window
layers on the even indices, window 128, 16-token blocks, MXFP4 experts) runs through TND's ring path
and is compared with Hugging Face's own eager `GptOssForCausalLM` on the same tokens. HF keeps the
full KV of every layer and masks the window layers, so it is the plain reference.

Terms. The *window ring* is the per-request store of the window layers' last 128 tokens of KV
(`tnd.kv_cache.WindowRingKV`). The *refill* is the re-run of a prefix hit's last blocks that fills
an empty ring (`BlockManager::window_ring_resume`). The *span* is 8 token ids no other token uses,
planted ``d`` positions before the end of the prompt.

`Engine` below is NOT the C++ engine: no pybind module is built on a laptop. It states the C++
rules in Python, each with the line it copies. A defect in the C++ lines themselves is outside what
this file can see.

CPU only. Skips when transformers has no `GptOssForCausalLM`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "GptOssForCausalLM"):
    pytest.skip("this transformers has no GptOssForCausalLM", allow_module_level=True)

from test_gpt_oss_model import HEAD_DIM, KV_HEADS, build_models  # noqa: E402
from tnd.kv_cache import PagedKVCache, WindowRingKV  # noqa: E402
from tnd.models.gpt_oss import window_ring_rows  # noqa: E402

WINDOW, BLOCK, LAYERS, VOCAB = 128, 16, 6, 256   # gpt-oss-120b: 128, 16, 36 layers
FILLER = 200                                     # filler tokens are ids 0..199
SPAN = list(range(240, 248))                     # the planted span: ids nothing else uses
DECODES, NEW_TOKENS, TAIL = 160, 90, 12          # turn-1 output, turn-2 new prompt, turn-2 output
# Distances from the span to the end of the prompt: inside one window, a few windows, and
# thousands of tokens (the largest a laptop CPU runs in about a minute; the benchmark's is 75,000).
DISTANCES = (40, 300, 1000, 4000, 8000)
TOL = 2e-5                                       # fp32 on both sides; the measured gap is ~1e-6


class Engine:
    """The C++ engine's block, hash and ring rules on one CPU cache, for one model.

    - Pool: blocks leave the front of the free list and come back at its tail; a request frees
      its blocks last block first, so a conversation's tail is evicted before its head
      (`BlockManager::free_request`, block_manager.cpp:1455-1472).
    - Hash: a block is cached once it is full and computed; the key is every token up to its end.
    - Prefix hit (`scheduler_core.cpp:1430-1480`): the start is the hit, at most ``prompt - 1``,
      cut to a block edge, then moved back ``refill_blocks`` blocks (`window_ring_resume`,
      block_manager.cpp:946-949). The request attaches every hit block.
    - Ring (`BlockManager::allocate_slots`, block_manager.cpp:384-420): the last ring freed is the
      next one handed out; ``refill_end`` is the end of the hit blocks. A position below it gets
      slot -1 in the block pool (`batch_assembler.cpp:214-222`).
    - Window arrays: `window_ring_rows`, the numpy copy of `BlockManager::write_window_ring_row`.
    """

    def __init__(self, tnd, *, blocks: int, rings: int):
        self.tnd, self.layout = tnd, tnd.window_ring
        pool_layers = len(tnd.layers) if self.layout is None else len(self.layout.full_layers)
        self.kv = PagedKVCache(num_layers=pool_layers, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                               num_blocks=blocks, block_size=BLOCK, dtype=torch.float32,
                               device="cpu")
        self.kv._flashinfer_runner = None
        if self.layout is not None:
            self.kv.window_ring = WindowRingKV(self.layout, max_seqs=rings, block_size=BLOCK,
                                               num_kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                                               dtype=torch.float32, device="cpu")
        self.free = list(range(blocks))
        self.refs = [0] * blocks
        self.hash_of, self.block_of = {}, {}
        self.ring_free = list(range(rings - 1, -1, -1))          # ring 0 first
        self.reqs = {}
        self.hidden = {}                                         # request -> {position: [layers]}
        self._rows = []
        for old in getattr(tnd, "_long_range_hooks", ()):         # one engine's hooks at a time
            old.remove()
        tnd._long_range_hooks = [layer.register_forward_hook(self._keep_hidden)
                                 for layer in tnd.layers]

    def _keep_hidden(self, module, args, out):
        """Every layer's output per (request, position), for `first_difference`. A TND layer
        returns (its MLP's output, the residual before it); their sum is HF's layer output."""
        out = out[0] + out[1]
        for row, (rid, pos) in enumerate(self._rows):
            self.hidden.setdefault(rid, {}).setdefault(pos, []).append(out[row].detach().clone())

    def admit(self, rid: int, prompt: list) -> dict:
        hit = 0
        while (hit + 1) * BLOCK <= len(prompt) and tuple(prompt[:(hit + 1) * BLOCK]) in self.block_of:
            hit += 1
        start = min(hit * BLOCK, len(prompt) - 1)
        start -= start % BLOCK
        if self.layout is not None and start > 0:
            start = max(0, start - self.layout.refill_blocks(BLOCK) * BLOCK)
        blocks = [self.block_of[tuple(prompt[:(k + 1) * BLOCK])] for k in range(hit)]
        for b in blocks:
            if self.refs[b] == 0:
                self.free.remove(b)
            self.refs[b] += 1
        req = dict(tokens=list(prompt), prompt=len(prompt), blocks=blocks, computed=start,
                   hit=hit * BLOCK, ring=self.ring_free.pop() if self.layout is not None else 0,
                   refill_end=max(start, hit * BLOCK) if self.layout is not None else 0)
        self.reqs[rid] = req
        return req

    def finish(self, rid: int) -> None:
        req = self.reqs.pop(rid)
        if self.layout is not None:
            self.ring_free.append(req["ring"])
        for b in reversed(req["blocks"]):
            self.refs[b] -= 1
            if self.refs[b] == 0:
                self.free.append(b)

    def _grow(self, req: dict, tokens: int) -> None:
        while len(req["blocks"]) * BLOCK < tokens:
            b = self.free.pop(0)
            if b in self.hash_of:                                # evict the cached content
                del self.block_of[self.hash_of.pop(b)]
            self.refs[b] = 1
            req["blocks"].append(b)

    def step(self, rows: list) -> dict:
        """One engine step. ``rows``: [(request, new tokens)], decode rows first. Returns
        {request: logits of its new tokens}."""
        reqs = [self.reqs[rid] for rid, _ in rows]
        decode = [r["computed"] >= r["prompt"] for r in reqs]
        assert decode == sorted(decode, reverse=True), "decode rows come first"
        tokens, positions, slots, qsl, self._rows = [], [], [], [0], []
        for (rid, n), r in zip(rows, reqs):
            c = r["computed"]
            self._grow(r, c + n)
            tokens += r["tokens"][c:c + n]
            positions += range(c, c + n)
            slots += [r["blocks"][p // BLOCK] * BLOCK + p % BLOCK if p >= r["refill_end"] else -1
                      for p in range(c, c + n)]
            qsl.append(qsl[-1] + n)
            self._rows += [(rid, p) for p in range(c, c + n)]
        lens = [r["computed"] + n for (_, n), r in zip(rows, reqs)]
        width = max(len(r["blocks"]) for r in reqs)
        table = [r["blocks"] + [0] * (width - len(r["blocks"])) for r in reqs]
        n_dec = sum(decode)
        if self.layout is not None:
            wbt, wsl, wsm = window_ring_rows(
                [r["ring"] for r in reqs], self.kv.window_ring.ring_blocks, BLOCK,
                self.layout.window, [r["computed"] for r in reqs], [n for _, n in rows])
            self.tnd.bind_window_ring(self.kv, query_start_loc=qsl, seq_lens=lens,
                                      num_decodes=n_dec, window_block_table=wbt,
                                      window_seq_lens=wsl, window_slot_mapping=wsm)
        with torch.no_grad():
            out = self.tnd(torch.tensor(tokens), torch.tensor(positions), self.kv,
                           torch.tensor(slots), torch.tensor(table), torch.tensor(lens),
                           torch.tensor(qsl), n_dec, len(rows) - n_dec, max(lens))
        got = {}
        for i, ((rid, n), r) in enumerate(zip(rows, reqs)):
            got[rid] = out[qsl[i]:qsl[i + 1]]
            r["computed"] += n
            for k in range(r["computed"] // BLOCK):              # cache the blocks now full
                b, key = r["blocks"][k], tuple(r["tokens"][:(k + 1) * BLOCK])
                if b not in self.hash_of and key not in self.block_of:
                    self.hash_of[b], self.block_of[key] = key, b
        return got

    def prefill(self, rid: int, chunk: int, others=()) -> dict:
        """Run the request's prompt in chunks of ``chunk`` tokens. ``others``: requests that
        decode one token in every one of those steps, as running rows do. Returns
        {position: logits} for this request."""
        r, got = self.reqs[rid], {}
        while r["computed"] < r["prompt"]:
            c, n = r["computed"], min(chunk, r["prompt"] - r["computed"])
            out = self.step([(o, 1) for o in others if self._feed(o)] + [(rid, n)])
            got.update({c + i: out[rid][i] for i in range(n)})
        return got

    def _feed(self, rid: int) -> bool:
        r = self.reqs[rid]
        return r["computed"] < len(r["tokens"])

    def decode(self, rid: int, tokens: list, others=()) -> dict:
        """Teacher-forced decode: feed ``tokens`` one per step. Returns {position: logits}."""
        r, got = self.reqs[rid], {}
        for t in tokens:
            r["tokens"].append(t)
            c = r["computed"]
            got[c] = self.step([(o, 1) for o in others if self._feed(o)] + [(rid, 1)])[rid][0]
        return got


def reference(hf, ids):
    """HF's logits and every layer's output for one sequence."""
    with torch.no_grad():
        out = hf(input_ids=torch.tensor([ids]), output_hidden_states=True)
    return out.logits[0], [h[0] for h in out.hidden_states[1:]]


def gap(got: dict, want: torch.Tensor) -> float:
    """Largest absolute logit difference over the positions in ``got``."""
    pos = sorted(got)
    return float((torch.stack([got[p] for p in pos]) - want[pos]).abs().max())


def first_difference(engine: Engine, rid: int, positions, hidden) -> str:
    """The first layer, then the first position in it, where TND's layer output leaves HF's.
    HF's last entry is taken after the final norm, so the last layer is not compared. The
    bound is 1e-4: layer outputs have rms 1 to 5 here and agree to 5e-6."""
    for layer in range(len(hidden) - 1):
        for p in sorted(positions):
            mine = engine.hidden.get(rid, {}).get(p)
            if mine is None:
                continue
            # a position run twice (never here for a kept position) keeps its last pass
            d = float((mine[layer - len(hidden)] - hidden[layer][p]).abs().max())
            if d > 1e-4:
                kind = "window" if layer % 2 == 0 else "full"
                return f"first difference: layer {layer} ({kind}), position {p}, {d:.3e}"
    return "no layer output differs above the tolerance: the difference is in the final norm or head"


def session(d: int, gen):
    """One session's tokens with the span ``d`` positions before the end of the turn-2 prompt:
    (tokens, turn-1 prompt length, turn-2 prompt length). The tokens run ``TAIL`` past it."""
    prompt2 = max(d + 64, 704)
    ids = torch.randint(0, FILLER, (prompt2 + TAIL,), generator=gen).tolist()
    ids[prompt2 - d:prompt2 - d + len(SPAN)] = SPAN
    return ids, prompt2 - NEW_TOKENS - DECODES, prompt2


def chunk_for(prompt: int) -> int:
    """A prompt chunk that is no multiple of the block, cuts the prompt at least 3 times, and
    has a boundary where the window before it wraps the ring's end."""
    return min(500, prompt // 4 + 3)


def wraps(boundaries, ring_blocks: int) -> bool:
    """Whether some chunk starts where the window before it wraps the ring: its first block's
    ring place is above its last block's."""
    return any(((c - WINDOW + 1) // BLOCK) % ring_blocks > ((c - 1) // BLOCK) % ring_blocks
               for c in boundaries if c >= WINDOW)


def plant_recall(hf) -> None:
    """Make the full layers read the span from any distance, as a model that recalls does.

    Random weights spread attention evenly: 8 tokens among 4,000 then move the last logits by
    7.5e-6, less than the tolerance, and equal logits would prove nothing about long range.
    So the span tokens carry a marker direction in their embedding, each full layer's key
    projection copies the marker into the slowest rotary pair (it turns by under 0.2 rad over
    4,000 positions), and the query bias has a constant there. Every later query then puts
    36 to 90 % of its full-layer attention on the span from 4,000 positions away and the rest
    on the other tokens, so a wrong KV row elsewhere still shows. Window layers stay random."""
    half = HEAD_DIM // 2
    slow = half - 1                                   # the lowest rotary frequency, first half
    marker = torch.zeros(hf.config.hidden_size)
    marker[0] = 20.0                                  # large beside a layer's output (rms 1-5)
    hf.model.embed_tokens.weight[SPAN] += marker
    for i, layer in enumerate(hf.model.layers):
        if i % 2 == 0:
            continue
        attn = layer.self_attn
        for g in range(KV_HEADS):
            attn.k_proj.weight[g * HEAD_DIM + slow, 0] += 1.0
        for h in range(hf.config.num_attention_heads):
            attn.q_proj.bias[h * HEAD_DIM + slow] = 3.0


def build():
    hf, tnd, _ = build_models(layers=LAYERS, window=WINDOW, vocab=VOCAB, prepare=plant_recall)
    return hf, tnd


@pytest.fixture(scope="module")
def models():
    return build()


def run_cases(hf, tnd, d: int, gen) -> dict:
    """Cases a to e at distance ``d``; {case: (largest logit difference, positions compared,
    why it differs or "")}."""
    ids, p1, p2 = session(d, gen)
    want, hidden = reference(hf, ids)
    ring = tnd.window_ring
    R = ring.ring_blocks(BLOCK)
    chunk = chunk_for(p2)
    assert chunk % BLOCK and -(-p2 // chunk) >= 3
    assert wraps(range(chunk, p2, chunk), R)
    pool = dict(blocks=2 * (len(ids) // BLOCK + 2) + 64, rings=3)
    out = {}

    def record(case, engine, rid, got):
        g = gap(got, want)
        why = first_difference(engine, rid, got, hidden) if g > TOL else ""
        out[case] = (g, len(got), why)

    # a. one cold prefill of the whole prompt
    e = Engine(tnd, **pool)
    e.admit(0, ids[:p2])
    record("a", e, 0, e.prefill(0, p2))

    # b. the same prompt in chunks
    e = Engine(tnd, **pool)
    e.admit(0, ids[:p2])
    record("b", e, 0, e.prefill(0, chunk))

    # c. prefill, then decode past one full turn of the ring (R blocks)
    assert DECODES > R * BLOCK
    e = Engine(tnd, **pool)
    e.admit(0, ids[:p2 - DECODES])
    e.prefill(0, chunk)
    record("c", e, 0, e.decode(0, ids[p2 - DECODES:p2]))

    def turn_one(engine):
        engine.admit(0, ids[:p1])
        engine.prefill(0, chunk)
        engine.decode(0, ids[p1:p1 + DECODES])
        engine.finish(0)

    def turn_two(engine, others=()):
        req = engine.admit(1, ids[:p2])
        assert req["hit"] > 0 and req["computed"] == max(0, req["hit"] - ring.refill_blocks(BLOCK) * BLOCK)
        got = engine.prefill(1, chunk, others)
        got = {p: v for p, v in got.items() if p >= req["refill_end"]}   # the refill emits nothing
        got.update(engine.decode(1, ids[p2:], others))
        return req, got

    # d. turn 2 hits turn 1's prefix; the ring is refilled
    e = Engine(tnd, **pool)
    turn_one(e)
    req, got = turn_two(e)
    assert req["hit"] == (p1 + DECODES) // BLOCK * BLOCK and req["ring"] == 0
    record("d", e, 1, got)

    # e. the same, after two other conversations ran in between: one took the ring turn 1 used
    #    and still decodes beside turn 2, the other left its KV in the ring turn 2 gets, and
    #    their blocks came from the pool, so the tail of turn 1's cached blocks was evicted.
    other = [torch.randint(0, FILLER, (n,), generator=gen).tolist() for n in (330, 420)]
    used = -(-(p1 + DECODES) // BLOCK) + sum(-(-len(o) // BLOCK) for o in other)
    e = Engine(tnd, blocks=used - 6, rings=3)
    turn_one(e)
    e.admit(2, other[0][:300])
    e.admit(3, other[1][:400])
    assert (e.reqs[2]["ring"], e.reqs[3]["ring"]) == (0, 1)
    e.step([(2, 300), (3, 400)])
    e.decode(3, other[1][400:])
    e.finish(3)
    e.reqs[2]["tokens"] = list(other[0])            # request 2 decodes beside turn 2
    req, got = turn_two(e, others=(2,))
    assert 0 < req["hit"] < (p1 + DECODES) // BLOCK * BLOCK and req["ring"] == 1
    record("e", e, 1, got)
    return out


def test_a_span_planted_far_back_reaches_the_logits_through_the_ring_and_the_refill(models):
    """Cases a to e at every distance equal HF's logits. A failure names the first layer and
    position that differ. The table goes to stdout (`pytest -s`)."""
    hf, tnd = models
    assert tnd.window_ring.window_layers == (0, 2, 4) and tnd.window_ring.full_layers == (1, 3, 5)
    assert tnd.window_ring.ring_blocks(BLOCK) == 9 and tnd.window_ring.refill_blocks(BLOCK) == 24
    gen = torch.Generator().manual_seed(7)
    failures = []
    print(f"\n{'distance':>8} {'case':>4} {'max |dlogit|':>13} {'positions':>9}")
    for d in DISTANCES:
        for case, (g, n, why) in run_cases(hf, tnd, d, gen).items():
            print(f"{d:>8} {case:>4} {g:>13.3e} {n:>9}")
            if g > TOL:
                failures.append(f"distance {d}, case {case}: {g:.3e} over {n} positions; {why}")
    assert not failures, "\n".join(failures)


def test_the_span_moves_the_last_logits_and_the_ring_switch_gives_the_full_cache(models, monkeypatch):
    """Two checks that the comparison above means something.

    1. The last logits depend on the span 4,000 tokens back: replacing it with filler moves them
       by far more than the tolerance, so equal logits are not equal by accident.
    2. `TND_GPT_OSS_WINDOW_RING=0` (the A/B switch) builds the model with no ring: every layer
       keeps its full KV in the block pool, and the logits still equal HF's."""
    hf, tnd = models
    gen = torch.Generator().manual_seed(11)
    ids, _, p2 = session(4000, gen)
    want, _ = reference(hf, ids[:p2])
    plain = list(ids[:p2])
    plain[p2 - 4000:p2 - 4000 + len(SPAN)] = torch.randint(0, FILLER, (len(SPAN),), generator=gen).tolist()
    moved = float((reference(hf, plain)[0][-1] - want[-1]).abs().max())
    print(f"\nreplacing the span 4,000 tokens back moves the last logits by {moved:.3e}")
    assert moved > 20 * TOL

    from tnd.kv_spec import window_ring_layout
    monkeypatch.setenv("TND_GPT_OSS_WINDOW_RING", "0")
    assert window_ring_layout(hf.config) is None
    _, flat = build()
    assert flat.window_ring is None
    e = Engine(flat, blocks=p2 // BLOCK + 2, rings=1)
    assert e.kv.cache.shape[0] == LAYERS and not hasattr(e.kv, "window_ring")
    e.admit(0, ids[:p2 - 20])
    e.prefill(0, chunk_for(p2))
    off = gap(e.decode(0, ids[p2 - 20:p2]), want)
    print(f"ring off, chunked prefill then 20 decodes at distance 4,000: {off:.3e}")
    assert off <= TOL
    monkeypatch.delenv("TND_GPT_OSS_WINDOW_RING")
    assert window_ring_layout(hf.config) is not None
    for unset in ("1", "", "on"):
        monkeypatch.setenv("TND_GPT_OSS_WINDOW_RING", unset)
        assert window_ring_layout(hf.config) is not None


# ---------------------------------------------------------------------------------------------
# A whole session: six turns, each a prefix hit on the one before, the last one past 20,000 tokens.
#
# Autobench's `gptoss-auto-h100` contract (probe_every 2, probe_distance 8000) asks a value planted
# in an earlier turn. Its sessions reach turn 6 and beyond, so every turn starts from a hit whose
# ring is refilled, and the hit chain stacks: turn 6 hits blocks that turn 5 computed after its own
# hit. The cases above stop at turn 2 and at 8,064 tokens. This one runs the chain.

CHAIN_ENDS = (3000, 6500, 10000, 13500, 17000, 20500)   # each turn's prompt length; one turn adds ~3,500
SPAN_AT = 40                                            # the planted span starts 40 tokens into the session
CHAIN_CHUNK = 1000                                      # the served engine prefills 1,024 rows a step; 1,000 is no block multiple
EVICT_MARGIN = 40                                       # blocks the last turn's neighbour takes beyond the never-used ones


def reference_chunked(hf, ids, chunk=1500):
    """HF's eager logits for ``ids`` through a growing KV cache, ``chunk`` tokens at a time.

    One forward over 20,000 tokens would hold a [heads, 20000, 20000] fp32 score tensor per
    layer (6 GB for 4 heads). A cached forward holds [heads, chunk, length]. Its logits equal the
    one-shot forward's: measured gap 0.0 at 4,500 tokens on this model."""
    from transformers import DynamicCache
    try:
        cache = DynamicCache(config=hf.config)          # transformers >= 5: per-layer cache types from the config
    except TypeError:
        cache = DynamicCache()
    out = []
    with torch.no_grad():
        for lo in range(0, len(ids), chunk):
            part = torch.tensor([ids[lo:lo + chunk]])
            pos = torch.arange(lo, lo + part.shape[1])[None]
            out.append(hf(input_ids=part, past_key_values=cache, use_cache=True, position_ids=pos).logits[0])
    return torch.cat(out)


def run_chain(tnd, ids, gen):
    """Turn k admits ``ids[:CHAIN_ENDS[k]]``, prefills what the hit leaves, decodes ``DECODES`` teacher-forced
    tokens and finishes. Before the last turn a neighbour conversation takes more blocks than the pool
    holds never-used, so it evicts the tail of the chain's cached blocks and leaves its own KV in the
    chain's ring. Returns ({turn: {position: logits}}, [(turn, hit, previous length, refill_end)])."""
    last = CHAIN_ENDS[-1] + DECODES
    e = Engine(tnd, blocks=last // BLOCK + 24, rings=3)
    got, hits, prev = {}, [], 0
    for k, end in enumerate(CHAIN_ENDS):
        if k == len(CHAIN_ENDS) - 1:
            fresh = sum(1 for b in e.free if b not in e.hash_of)
            neighbour = torch.randint(0, FILLER, ((fresh + EVICT_MARGIN) * BLOCK,), generator=gen).tolist()
            e.admit(99, neighbour)
            e.prefill(99, 1024)
            e.finish(99)
        req = e.admit(k, ids[:end])
        hits.append((k, req["hit"], prev, req["refill_end"]))
        turn = {p: v for p, v in e.prefill(k, CHAIN_CHUNK).items() if p >= req["refill_end"]}
        turn.update(e.decode(k, ids[end:end + DECODES]))
        e.finish(k)
        got[k] = turn
        prev = end + DECODES
    return got, hits


def test_a_six_turn_session_past_20000_tokens_equals_hf_through_stacked_hits_and_an_eviction(models):
    """Every logit TND emits in six chained turns equals HF's, the span 20,000 tokens back included.

    Turn 1 is cold. Turns 2 to 6 each hit the blocks of the turn before and refill the ring. Before
    turn 6 a neighbour evicts part of turn 5's cached tail, so turn 6's hit is a partial one and the
    ring it gets holds the neighbour's KV. The reference is HF with the full KV of every layer, in
    one pass over the whole stream."""
    hf, tnd = models
    gen = torch.Generator().manual_seed(13)
    ids = torch.randint(0, FILLER, (CHAIN_ENDS[-1] + DECODES,), generator=gen).tolist()
    ids[SPAN_AT:SPAN_AT + len(SPAN)] = SPAN
    want = reference_chunked(hf, ids)
    # the comparison means something: the last turn's logits depend on a span 20,000 tokens back
    plain = list(ids)
    plain[SPAN_AT:SPAN_AT + len(SPAN)] = torch.randint(0, FILLER, (len(SPAN),), generator=gen).tolist()
    moved = float((reference_chunked(hf, plain)[-1] - want[-1]).abs().max())
    got, hits = run_chain(tnd, ids, gen)
    print(f"\nreplacing the span {CHAIN_ENDS[-1] + DECODES - SPAN_AT:,} tokens back moves the last logits by {moved:.3e}")
    print(f"{'turn':>4} {'prompt':>7} {'hit':>7} {'previous':>8} {'refill_end':>10} {'positions':>9} {'max |dlogit|':>13}")
    worst = 0.0
    for (k, hit, prev, refill_end), end in zip(hits, CHAIN_ENDS):
        g = gap(got[k], want)
        worst = max(worst, g)
        print(f"{k + 1:>4} {end:>7} {hit:>7} {prev:>8} {refill_end:>10} {len(got[k]):>9} {g:>13.3e}")
    assert moved > 20 * TOL
    assert hits[0][1] == 0 and all(0 < h for _, h, _, _ in hits[1:])
    # turns 2 to 5 reuse the whole previous turn; turn 6 reuses part of it, after the eviction
    assert all(hit == prev // BLOCK * BLOCK for _, hit, prev, _ in hits[1:-1])
    assert 0 < hits[-1][1] < hits[-1][2] // BLOCK * BLOCK
    assert worst <= TOL, f"largest gap {worst:.3e}"
