"""The HCA accumulators per request, driven by the real scheduler.

`tests/test_v4_request_ring.py` hands the model the request slot by hand. Here
it comes from the C++ engine's batch (`req_slots`, with request slots switched
on) through the model runner's own bind
(`GenerationModelRunner._bind_request_slots`), so
the whole contract is exercised: chunked prefill whose chunks start and end
mid-block, rows that get no token budget and sit out a step, requests that
finish and whose index the next request takes, an abort, and a prefix-cache
hit that starts a new request at a block boundary.

Each scenario runs twice with the same engine configuration -- once with the
HCA ring per block, once per request -- and every logit must be equal.

Needs the compiled engine (`_paged_core`) from the build directory; skipped
without it. Run: ``python -m pytest tests/test_v4_request_ring_engine.py -q``
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
# The build directory holds a complete `tnd` package next to the compiled
# engine, so it replaces the source tree on the path rather than joining it.
_BUILD = None
for _cand in (os.environ.get("TND_BUILD_DIR"), "build"):
    if _cand:
        _p = _cand if os.path.isabs(_cand) else os.path.join(_HERE, "..", _cand)
        if os.path.isdir(os.path.join(_p, "tnd")):
            _BUILD = _p
            break
sys.path.insert(0, _BUILD if _BUILD else os.path.join(os.path.dirname(_HERE), "python"))

import numpy as np                                                       # noqa: E402
import torch                                                             # noqa: E402

try:
    from tnd import EngineConfig, PagedAttentionEngine                   # noqa: E402
    from tnd.engine import _EngineCore                                   # noqa: E402
    HAVE_ENGINE = _EngineCore is not None
except Exception:                                                        # pragma: no cover
    HAVE_ENGINE = False

from tnd.models.deepseek_v4_runner import V4ForCausalLM                  # noqa: E402

BS, VOCAB, SLOTS, BLOCKS = 128, 64, 6, 40
CFG = dict(
    architectures=["DeepseekV4ForCausalLM"],
    compress_ratios=[0, 0, 4, 128, 0], num_hidden_layers=4, hidden_size=64,
    num_attention_heads=4, head_dim=32, qk_rope_head_dim=8, q_lora_rank=32,
    o_lora_rank=8, o_groups=2, sliding_window=8, vocab_size=VOCAB,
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
    num_blocks, block_size = BLOCKS, BS


def _model(ring: bool):
    torch.manual_seed(0)
    with mock.patch.dict(os.environ, {"TND_V4_WINDOW_PLANES": "0", "TND_V4_MTP": "0"}):
        m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=1024, dtype=torch.float32)
    if ring:
        m.set_spec_slot_space(SLOTS)
    return m


class Served:
    """A model behind the real engine, stepped synchronously with greedy
    sampling. ``log`` keeps every row's last logits, keyed by step and request."""

    def __init__(self, ring: bool, *, chunk: int = 0, budget: int = 512, caching: bool = False,
                 seqs: int = SLOTS):
        from tnd.model_runner import GenerationModelRunner
        cfg = EngineConfig()
        cfg.cache.num_gpu_blocks = BLOCKS
        cfg.cache.block_size = BS
        cfg.cache.enable_prefix_caching = caching
        cfg.scheduler.max_num_seqs = seqs
        cfg.scheduler.max_num_batched_tokens = budget
        cfg.scheduler.max_prefill_tokens = chunk
        cfg.max_blocks_per_seq = 8
        self.engine = PagedAttentionEngine(cfg)
        # Both models run under the same scheduling: slots on, as the serving
        # paths switch them on for a model that needs them.
        self.engine._core.set_request_slots(True)
        self.m = _model(ring)
        self._bind = GenerationModelRunner._bind_request_slots
        self._slots = GenerationModelRunner._request_slots
        self._out = None
        self.log, self.frames, self.n = {}, [], 0

    def step(self):
        """One engine step and its forward. Returns the batch (None when idle)."""
        batch = self.engine.step(self._out)
        self._out = None
        if int(batch["num_reqs"]) == 0:
            return None
        ids, last = self._forward(batch)
        self._out = {"req_ids": ids, "tokens": last.argmax(-1).numpy().astype(np.int32),
                     "finished": np.zeros(len(ids), dtype=bool)}
        return batch

    def _forward(self, batch):
        """Bind the batch's rows as the model runner does and run the forward.
        Logs every row's last logits; returns the rows' request ids and logits."""
        n, t = int(batch["num_reqs"]), int(batch["num_tokens"])
        self._bind(types.SimpleNamespace(model=self.m, _request_slots=self._slots), batch)
        seq = np.asarray(batch["seq_lens"][:n])
        with torch.no_grad():
            out = self.m(
                torch.from_numpy(np.asarray(batch["token_ids"][:t]).astype(np.int64)),
                torch.from_numpy(np.asarray(batch["positions"][:t]).astype(np.int64)),
                kv_cache=_Cache(),
                slot_mapping=torch.from_numpy(np.asarray(batch["slot_mapping"][:t]).astype(np.int64)),
                block_table=torch.from_numpy(np.asarray(batch["block_table"][:n]).astype(np.int32)),
                query_start_loc=torch.from_numpy(
                    np.asarray(batch["query_start_loc"][:n + 1]).astype(np.int64)),
                num_decodes=int(batch["num_decodes"]), num_prefills=int(batch["num_prefills"]),
                max_seq_len=int(seq.max()))
        last = out[torch.from_numpy(np.asarray(batch["sample_indices"][:n]).astype(np.int64))]
        ids = np.asarray(batch["req_ids"][:n]).astype(np.uint64).copy()
        for i, rid in enumerate(ids.tolist()):
            self.log[(self.n, rid)] = last[i].clone()
        frame = {k: np.asarray(batch[k][:n]).copy() for k in
                 ("req_ids", "req_indices", "req_slots", "block_table")}
        frame["starts"] = np.asarray(batch["positions"])[
            np.asarray(batch["query_start_loc"][:n])].copy()
        self.frames.append(frame)
        self.n += 1
        return ids, last

    def run(self, steps: int = 400):
        for _ in range(steps):
            if (self.step() is None and self.engine.num_waiting == 0
                    and self.engine.num_running == 0):
                return
        raise AssertionError("the engine did not drain")


class ServedAhead(Served):
    """The same model behind the engine in overlap mode, driven as the async
    serve loop drives it: `step_begin` schedules a frame and commits it, the
    forward runs, `step_end` folds the rows that sampled a token (a prefill
    chunk that does not finish its prompt samples none). ``between(self, batch)``
    runs after a frame is scheduled and before its forward."""

    def __init__(self, ring: bool, **cfg):
        super().__init__(ring, **cfg)
        self.engine._core.set_overlap_mode(True)
        self.prompt_len, self.between = {}, None

    def add(self, rid, tokens, max_new_tokens):
        self.prompt_len[rid] = len(tokens)
        self.engine.add_request(rid, tokens, max_new_tokens=max_new_tokens)

    def step(self):
        core = self.engine._core
        batch = core.step_begin()
        n = int(batch["num_reqs"])
        if n == 0:
            return None
        emits = np.array([int(s) >= self.prompt_len[int(r)] for r, s in
                          zip(batch["req_ids"][:n], batch["seq_lens"][:n])])
        if self.between is not None:
            self.between(self, batch)
        ids, last = self._forward(batch)
        core.step_end(ids[emits], last.argmax(-1).numpy().astype(np.int32)[emits],
                      np.zeros(int(emits.sum()), dtype=bool))
        return batch


def _tokens(seed: int, n: int):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (n,), generator=g).tolist()


@unittest.skipUnless(HAVE_ENGINE, "needs the compiled engine (_paged_core) from the build directory")
class RingEqualsBlocksUnderTheScheduler(unittest.TestCase):

    def _both(self, script, **cfg):
        runs = []
        for ring in (False, True):
            s = Served(ring, **cfg)
            script(s)
            self.assertEqual(s.m._comps[128].ring_of is not None, ring)
            runs.append(s)
        a, b = runs
        self.assertEqual(sorted(a.log), sorted(b.log), "the two runs scheduled different rows")
        self.assertGreater(len(a.log), 0)
        for key in sorted(a.log):
            self.assertTrue(torch.equal(a.log[key], b.log[key]),
                            f"step {key[0]} request {key[1]}: max diff "
                            f"{(a.log[key] - b.log[key]).abs().max().item()}")
        return b

    def test_the_batch_carries_the_request_slot(self):
        s = Served(True, chunk=96)
        s.engine.add_request(1, _tokens(1, 200), max_new_tokens=3)
        s.run()
        slots = {int(f["req_slots"][0]) for f in s.frames}
        self.assertEqual(slots, {0}, "one request keeps one slot")
        self.assertEqual([int(f["starts"][0]) for f in s.frames][:3], [0, 96, 192])

    def test_the_runner_asks_for_slots_only_for_a_model_that_binds_them(self):
        from tnd.model_runner import GenerationModelRunner
        ask = GenerationModelRunner.needs_request_slots
        self.assertTrue(ask(types.SimpleNamespace(model=_model(True))))
        self.assertFalse(ask(types.SimpleNamespace(model=_model(False))))
        self.assertFalse(ask(types.SimpleNamespace(model=torch.nn.Linear(2, 2))))

    def test_an_engine_without_request_slots_carries_none(self):
        cfg = EngineConfig()
        cfg.cache.num_gpu_blocks = BLOCKS
        cfg.cache.block_size = BS
        cfg.scheduler.max_num_seqs = SLOTS
        cfg.max_blocks_per_seq = 8
        engine = PagedAttentionEngine(cfg)
        engine.add_request(1, _tokens(1, 40), max_new_tokens=3)
        batch = engine.step(None)
        self.assertEqual(int(batch["num_reqs"]), 1)
        self.assertNotIn("req_slots", batch)

    def test_chunked_prefill_and_decode(self):
        """Chunks of 96 tokens: every chunk after the first starts mid-block,
        and they cross the block ends at 128 and 256."""
        def script(s):
            s.engine.add_request(1, _tokens(1, 250), max_new_tokens=20)    # decodes across 256
            s.engine.add_request(2, _tokens(2, 120), max_new_tokens=20)    # decodes across 128
            s.engine.add_request(3, _tokens(3, 300), max_new_tokens=5)
            s.run()
        self._both(script, chunk=96)

    def test_two_consecutive_chunks_equal_the_one_shot_prefill(self):
        """The same prompt in one piece and in chunks gives the same first token
        logits (to the tolerance of the two prefill paths)."""
        ids = _tokens(7, 290)
        logs = []
        for chunk in (0, 100):
            s = Served(True, chunk=chunk)
            s.engine.add_request(1, ids, max_new_tokens=2)
            s.run()
            logs.append([s.log[k] for k in sorted(s.log)][-2:])
        for a, b in zip(*logs):
            torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-4)

    def test_rows_without_budget_sit_out_and_continue(self):
        """Four decoding requests under a token budget of 2: two rows run per
        step and the others wait, so every row sits out steps mid-block and
        across a block end."""
        def script(s):
            for rid, n in ((1, 100), (2, 110), (3, 120), (4, 126)):
                s.engine.add_request(rid, _tokens(rid, n), max_new_tokens=12)
            # admit the prompts one step each, then starve the decode rows
            s.run()
        b = self._both(script, budget=130)
        sizes = {len(f["req_ids"]) for f in b.frames}
        self.assertTrue(len(sizes) > 1, "no step left a running row out")

    def test_a_finished_request_hands_its_index_to_the_next(self):
        def script(s):
            s.engine.add_request(1, _tokens(1, 190), max_new_tokens=4)
            s.run()
            s.engine.add_request(2, _tokens(2, 70), max_new_tokens=70)     # crosses 128
            s.run()
        b = self._both(script)
        owner = {}
        for f in b.frames:
            for rid, idx in zip(f["req_ids"].tolist(), f["req_slots"].tolist()):
                owner.setdefault(rid, idx)
        self.assertEqual(owner[1], owner[2], "the second request should reuse the slot")

    def test_a_queue_deeper_than_the_slot_space(self):
        """More requests than `max_num_seqs`: the ones that wait hold a request
        index past the slot space, and still run in a slot inside it."""
        def script(s):
            for rid in range(1, SLOTS + 4):
                s.engine.add_request(rid, _tokens(rid, 100 + 7 * rid), max_new_tokens=40)
            s.run()
        b = self._both(script)
        slots = np.concatenate([f["req_slots"] for f in b.frames])
        index = np.concatenate([f["req_indices"] for f in b.frames])
        self.assertTrue(((slots >= 0) & (slots < SLOTS)).all(), slots)
        self.assertGreaterEqual(int(index.max()), SLOTS, "no row waited with a high index")
        for f in b.frames:
            self.assertEqual(len(set(f["req_slots"].tolist())), len(f["req_slots"]))

    def test_identical_prompts_after_a_full_hit_write_blocks_of_their_own(self):
        """Two requests repeat a cached two-block prompt. Each recomputes the
        last block in chunks, in a block of its own, one behind the other in
        the same step. The later one is cancelled mid-block and an unrelated
        request takes its slot; the other must match the same request served
        with no twin."""
        prompt = _tokens(5, 2 * BS)

        def twins(s, twin=True):
            s.engine.add_request(1, prompt, max_new_tokens=3)
            s.run()
            s.engine.add_request(2, prompt, max_new_tokens=6)
            if twin:
                s.engine.add_request(3, prompt, max_new_tokens=6)
            s.step()                                    # request 2: 96 tokens of the block
            s.step()                                    # request 2 ends it; request 3: 64 tokens
            if twin:                                    # admit, then cancel: the serve loop's order
                s.engine.add_request(4, _tokens(9, 90), max_new_tokens=6)
                s.engine.abort(3)
            s.run()
        b = self._both(twins, caching=True, chunk=96)
        first = next(f for f in b.frames if 3 in f["req_ids"].tolist())
        rows = {rid: i for i, rid in enumerate(first["req_ids"].tolist())}
        self.assertEqual(first["starts"][rows[3]], BS, "the cut should rewind one block")
        self.assertEqual(first["block_table"][rows[2], 0], first["block_table"][rows[3], 0],
                         "the block before the cut is shared")
        self.assertNotEqual(first["block_table"][rows[2], 1], first["block_table"][rows[3], 1],
                            "the recomputed block must not be shared")
        solo = Served(True, caching=True, chunk=96)
        twins(solo, twin=False)
        mine = lambda s: [s.log[k] for k in sorted(s.log) if k[1] == 2]
        self.assertEqual(len(mine(b)), len(mine(solo)))
        for x, y in zip(mine(b), mine(solo)):
            torch.testing.assert_close(x, y, rtol=2e-4, atol=2e-4)

    def test_a_cancelled_requests_scheduled_chunk_runs_before_its_slot_is_reused(self):
        """One request slot, overlap mode. Request 1 is cancelled after a
        prefill chunk of it was scheduled: once before that chunk's forward
        (the forward still runs, writing the slot and blocks that are already
        free) and once after it. Request 2 then takes the same slot. Every
        logit of request 2 must equal request 2 served alone."""
        long, other = _tokens(1, 300), _tokens(2, 100)

        def run(cancel):
            s = ServedAhead(True, chunk=96, seqs=1)
            if cancel is not None:
                s.add(1, long, 5)
                self.assertIsNotNone(s.step())                  # chunk 1 of 4
                if cancel == "before the forward":
                    s.between = lambda s, batch: s.engine.abort(1)
                    self.assertIsNotNone(s.step())              # chunk 2: scheduled, cancelled, run
                    s.between = None
                else:
                    self.assertIsNotNone(s.step())              # chunk 2 ran
                    s.engine.abort(1)
                self.assertEqual(s.engine.num_running, 0, "the cancelled request still holds on")
            s.add(2, other, 60)                                 # decodes across position 128
            s.run()
            return s

        alone = run(None)
        want = [alone.log[k] for k in sorted(alone.log)]
        self.assertGreater(len(want), 60)
        for cancel in ("before the forward", "after the forward"):
            got = run(cancel)
            mine = [got.log[k] for k in sorted(got.log) if k[1] == 2]
            self.assertEqual(len(mine), len(want), cancel)
            slots = {int(f["req_slots"][0]) for f in got.frames}
            self.assertEqual(slots, {0}, "request 2 did not reuse the cancelled request's slot")
            for k, (x, y) in enumerate(zip(mine, want)):
                self.assertTrue(torch.equal(x, y), f"{cancel}: step {k} of request 2 differs, "
                                f"max {(x - y).abs().max().item()}")

    def test_an_abort_between_chunks(self):
        """Admissions come before cancellations between two steps, as in the
        serve loop (`admit_pending`, then `drain_cancellations`)."""
        def script(s):
            s.engine.add_request(1, _tokens(1, 300), max_new_tokens=5)
            s.step()                                    # first chunk
            s.engine.add_request(2, _tokens(2, 140), max_new_tokens=6)
            s.engine.abort(1)
            s.run()
        b = self._both(script, chunk=96)
        alone = Served(True, chunk=96)
        alone.engine.add_request(2, _tokens(2, 140), max_new_tokens=6)
        alone.run()
        mine = [b.log[k] for k in sorted(b.log) if k[1] == 2]
        want = [alone.log[k] for k in sorted(alone.log)]
        self.assertEqual(len(mine), len(want))
        for x, y in zip(mine, want):
            torch.testing.assert_close(x, y, rtol=2e-4, atol=2e-4)

    def test_a_prefix_cache_hit_starts_a_new_request_at_a_block_end(self):
        shared = _tokens(5, 256)

        def script(s):
            s.engine.add_request(1, shared + _tokens(6, 40), max_new_tokens=4)
            s.run()
            s.engine.add_request(2, shared + _tokens(8, 30), max_new_tokens=4)
            s.run()
        b = self._both(script, caching=True)
        first = next(f for f in b.frames if 2 in f["req_ids"].tolist())
        self.assertEqual(int(first["starts"][0]), 256,
                         "the second request should start after the cached prefix")


if __name__ == "__main__":
    unittest.main()
