"""DeepSeek-V4's decode graphs under expert parallelism, on NVIDIA GPUs.

Covers the V4 selecting graphs under EP and the convoy prefill-stall fix
(steps 1-2).

Every case skips without CUDA or without ``torch.classes.tnd_ep.EpDispatcher``.
Each rank is a spawned process with a real EpDispatcher over NCCL, wired by
``_ep_runner.maybe_attach_ep_dispatcher`` as serving does, and a tiny V4 whose
MoE layers hold this rank's share of the experts (``TND_EP_WORLD_SIZE`` /
``TND_EP_RANK`` at construction).

Each rank builds TWO identical models on one dispatcher: A, with the selecting
decode graphs (`TND_V4_SELECT_GRAPHS=1`), and B, without them. Every step runs
on A and then on B, on every rank, so each rank compares its own replayed step
with its own eager step: same weights, same EP group, same arena history.

1. Capture at load (`capture_select_graphs`): every rank captures the same keys
   in the same order; their warm-ups meet in the all-to-all.
2. A decode-only convoy step. Rank 0 replays its graph; on two GPUs rank 1
   runs eagerly (its bank is hidden for this step), so a captured dispatch meets
   an eager one. Every row equals B's.
3. A convoy step where rank 0 prefills a new prompt. Every rank's 1-token
   forward pads to `max_num_seqs` (4 here, the largest bucket) and replays its
   graph at exactly that bucket. Every real row equals B's, the prompt's last
   position included.

    python3 -m pytest tests/test_v4_ep_graphs_gpu.py -v
"""
from __future__ import annotations

import json
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from test_ep_row_exchange_gpu import _EP_OK, _EP_SKIP, _rank_env, _spawn  # noqa: E402

BUCKETS = [1, 2, 4]            # decode batch buckets; 4 = max_num_seqs
MAX_SEQS = 4
CTX = "16,64,384"              # context buckets; the toy's graph_ctx_limit is 11
LENS = [40, 41, 42, 43]        # prompts already in the cache, blocks 1..4
PROMPT = 8                     # the new prompt of step 3, block 5
REL = 1e-3                     # replay vs eager, as tests/test_v4_select_graphs.py


class _Cache:
    num_blocks, block_size = 8, 128


def _model(dev):
    from test_v4_cuda_graph_safety import stacked_model
    m = stacked_model("cuda").to(dev)
    m.set_spec_slot_space(MAX_SEQS)          # what the model runner tells it, before the arenas
    return m


def _prefill(m, tokens, block, dev):
    bs = _Cache.block_size
    n = len(tokens)
    return m(torch.tensor(tokens, device=dev), torch.arange(n, device=dev), kv_cache=_Cache(),
             slot_mapping=torch.tensor([block * bs + p for p in range(n)], device=dev),
             block_table=torch.tensor([[block]], device=dev),
             query_start_loc=torch.tensor([0, n], device=dev), num_prefills=1)


def _batch(rows, dev):
    """rows: [(tokens, first_position, block, is_pad)] -> forward inputs + pad set."""
    bs = _Cache.block_size
    ids, pos, sl, bt, qsl, pads = [], [], [], [], [0], set()
    for i, (toks, p, block, pad) in enumerate(rows):
        ids += toks
        pos += list(range(p, p + len(toks)))
        sl += [-1 if pad else block * bs + p + j for j in range(len(toks))]
        bt.append([0 if pad else block])
        qsl.append(qsl[-1] + len(toks))
        if pad:
            pads.add(i)
    t = lambda x: torch.tensor(x, device=dev)  # noqa: E731
    return t(ids), t(pos), t(sl), t(bt), t(qsl), frozenset(pads)


def _compare(got, want, idx):
    g, w = got[idx].float(), want[idx].float()
    rel = ((g - w).norm() / w.norm().clamp_min(1e-12)).item()
    return {"rel": rel, "argmax_equal": bool(torch.equal(g.argmax(-1), w.argmax(-1)))}


def _step(models, rows, plan, n_dec, n_pf, max_seq_len, dev):
    ids, pos, sl, bt, qsl, _ = _batch(rows, dev)
    outs = []
    for m in models:
        m.set_ep_lockstep(plan)
        outs.append(m(ids, pos, kv_cache=_Cache(), slot_mapping=sl, block_table=bt,
                      query_start_loc=qsl, num_decodes=n_dec, num_prefills=n_pf,
                      max_seq_len=max_seq_len))
    torch.cuda.synchronize()
    return outs


def _key_order(key):
    """Sort order of a ``[batch bucket, lane width]`` key: by bucket, the non-selecting
    lane (width None) first, then the selecting widths ascending. A plain sort fails
    on None beside an int."""
    bb, w = key
    return (bb, w is not None, w or 0)


def _worker(rank: int, world: int, out_dir: str) -> None:
    _rank_env(rank, world)
    os.environ.update(TND_EP_WORLD_SIZE=str(world), TND_EP_RANK=str(rank),
                      TND_V4_SELECT_GRAPHS="1", TND_V4_SELECT_GRAPH_CTX=CTX)
    from tnd._ep_runner import EpLockstepPlan, _moe_modules, maybe_attach_ep_dispatcher

    dev = torch.device("cuda", rank)
    a, b = _model(dev), _model(dev)
    d = maybe_attach_ep_dispatcher(a, max_batch_size=MAX_SEQS, max_num_batched_tokens=64)
    for moe in _moe_modules(b):
        moe.attach_ep_dispatcher(d)
    if world == 1:
        # Serving at EP=1 runs the experts in place and takes the plain path
        # (`V4MoE._forward_ep`, `V4ForCausalLM._ep_moes`). This test checks the
        # lockstep graphs, so its one-GPU arm forces the loopback exchange.
        for moe in _moe_modules(a) + _moe_modules(b):
            moe._ep_force_exchange = True
    g = torch.Generator().manual_seed(100 + rank)
    seqs = [torch.randint(0, 64, (n,), generator=g).tolist() for n in LENS]
    rep = {"rank": rank}
    with torch.inference_mode():
        for m in (a, b):                       # same lengths on every rank: same dispatches
            for i, toks in enumerate(seqs):
                _prefill(m, toks, i + 1, dev)
        a.prepare_for_graph_capture(BUCKETS)
        a.capture_select_graphs()              # 1. at load, every rank, one order
        bank = a._select_graphs
        rep["keys"] = sorted(([k[0], k[1]] for k in bank._graphs), key=_key_order)

        # 2. decode-only: rank 0 replays, rank 1 runs eagerly (bank hidden)
        nxt = torch.randint(0, 64, (MAX_SEQS,), generator=g).tolist()
        rows = [([nxt[i]], LENS[i], i + 1, False) for i in range(MAX_SEQS)]
        plan = EpLockstepPlan(MAX_SEQS, 0, True, False, frozenset())
        r0 = bank.replays
        if rank > 0:
            a._select_graphs = None
        got_a, got_b = _step((a, b), rows, plan, MAX_SEQS, 0, max(LENS) + 1, dev)
        a._select_graphs = bank
        rep["decode_only"] = _compare(got_a, got_b, slice(0, MAX_SEQS))
        rep["decode_only"]["replays"] = bank.replays - r0

        # 3. rank 0 prefills a new prompt; every rank's 1-token forward replays at
        # Bb == max_num_seqs. T_group = PROMPT + 3 = 11 on every rank.
        nxt2 = torch.randint(0, 64, (MAX_SEQS,), generator=g).tolist()
        if rank == 0:
            prompt = torch.randint(0, 64, (PROMPT,), generator=g).tolist()
            rows = [(prompt, 0, 5, False)] + [([nxt2[i]], LENS[i] + 1, i + 1, False) for i in range(3)]
            n_dec, n_pf, pads, real = 3, 1, frozenset(), [PROMPT - 1] + [PROMPT + i for i in range(3)]
        else:
            rows = [([nxt2[i]], LENS[i] + 1, i + 1, False) for i in range(MAX_SEQS)]
            rows += [([0] * (PROMPT + 3 - MAX_SEQS), 0, 0, True)]
            n_dec, n_pf, pads, real = MAX_SEQS, 1, frozenset({MAX_SEQS}), list(range(MAX_SEQS))
        plan = EpLockstepPlan(PROMPT + 3, 1, True, True, pads)
        r0 = bank.replays
        got_a, got_b = _step((a, b), rows, plan, n_dec, n_pf, max(LENS) + 2, dev)
        rep["prefill_step"] = _compare(got_a, got_b, real)
        rep["prefill_step"]["replays"] = bank.replays - r0
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(rep, f)
    del a, b, d
    torch.cuda.synchronize()


@unittest.skipUnless(_EP_OK, _EP_SKIP)
class V4DecodeGraphsUnderEp(unittest.TestCase):
    def _check(self, reports, world):
        # Every batch bucket holds the non-selecting lane (None, contexts up to
        # graph_ctx_limit), which `select_graph_keys` lists first and
        # `capture_select_graphs` captures at load whenever it captures at all (under
        # EP it does, without MTP), then the selecting widths: CTX's buckets past the
        # toy's graph_ctx_limit of 11, each // the indexed ratio of 4 (16, 64, 384 ->
        # 4, 16, 96).
        want_keys = sorted(([bb, w] for bb in BUCKETS for w in (None, 4, 16, 96)),
                           key=_key_order)
        for r in reports:
            rank = r["rank"]
            self.assertEqual(want_keys, r["keys"], f"rank {rank}: keys captured at load")
            do = r["decode_only"]
            self.assertTrue(do["argmax_equal"], f"rank {rank} decode-only: {do}")
            self.assertLess(do["rel"], REL, f"rank {rank} decode-only: {do}")
            self.assertEqual(1 if rank == 0 else 0, do["replays"], f"rank {rank} decode-only")
            pf = r["prefill_step"]
            self.assertTrue(pf["argmax_equal"], f"rank {rank} prefill step: {pf}")
            self.assertLess(pf["rel"], REL, f"rank {rank} prefill step: {pf}")
            self.assertEqual(1, pf["replays"], f"rank {rank} prefill step")
        self.assertEqual(world, len(reports))

    def test_one_gpu(self):
        self._check(_spawn(self, _worker, 1), 1)

    def test_two_gpus_a_replay_meets_an_eager_step(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("needs 2 GPUs")
        self._check(_spawn(self, _worker, 2), 2)


if __name__ == "__main__":
    unittest.main()
