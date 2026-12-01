"""DeepSeek-V4.1 under the EP convoy: every rank makes the same collectives, and
Engram rows come from their owners (CPU).

Placement plan Phases 2 and 3, the CPU half. Three EP ranks run as threads in one
process. Each holds a 1/3 row shard of every Engram table and reaches the other
rows through ``EngramExchange`` over ``ThreadTransport``. The MoE dispatch is V4's
EP=1 model (``test_ep_v4_lockstep``'s recorder): it logs every dispatch's M per
rank.

The batches differ per rank, as data-parallel attention makes them:
- step 1, prompts: rank 0 has one of 12 tokens, rank 1 two (9 and 5), rank 2
  none (all pad);
- step 2, one decode token per sequence; rank 2 has only pad rows.

Pinned:
1. Every rank makes the same dispatches with the same M, and the same number of
   Engram exchanges: one forward per multi-token row of the busiest rank plus one on
   the per-row path, one per step with ``TND_V41_ONE_FORWARD=1``. A mismatch is the trap the convoy exists to prevent (V4-Flash
   EP8, 2026-09-24: "dispatch M mismatch across ranks").
2. Each rank's real rows decode the token its batch decodes alone, with whole
   Engram tables and no lockstep. Logits are within 1e-5; the padded dispatches
   change only GEMM row counts.
3. An Engram exchange returns exactly the rows a whole-table lookup returns.

    python3 -m pytest tests/test_ep_v41_lockstep.py -v
"""
from __future__ import annotations

import os
import sys
import threading
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

W, BS = 3, 16


class _Recorder:
    """EP=1 model of ep_dispatch / ep_combine, per thread (= per rank)."""

    def __init__(self):
        self.local = threading.local()
        self.calls: dict[int, list[int]] = {}
        self.lock = threading.Lock()

    def ep_dispatch(self, dispatcher, hidden, topk_ids, topk_w):
        T, k = topk_ids.shape
        with self.lock:
            self.calls.setdefault(getattr(self.local, "rank", -1), []).append(T * k)
        st = self.local.__dict__.setdefault("stack", [])
        st.append((T, k, topk_w.reshape(-1)))
        return (hidden.repeat_interleave(k, dim=0), topk_w.reshape(-1).clone(),
                topk_ids.reshape(-1).to(torch.int32))

    def ep_combine(self, dispatcher, packet_out):
        T, k, w = self.local.stack.pop()
        return ((packet_out.float() * w.unsqueeze(-1)).reshape(T, k, -1).sum(1)).to(torch.bfloat16)


@unittest.skipIf(torch is None, "torch not installed")
class ExchangeEqualsWholeTable(unittest.TestCase):
    def test_three_ranks_ask_for_random_rows(self):
        from tnd.models.deepseek_v41_engram_ep import EngramExchange, ThreadTransport
        from tnd.models.deepseek_v41_layers import EngramTable
        g = torch.Generator().manual_seed(2)
        rows, hd = 100, 64
        full = EngramTable(rows, hd)
        with torch.no_grad():
            full.weight.copy_((torch.randn(rows, hd, generator=g) * 3).to(torch.float8_e4m3fn))
            full.scale.copy_(torch.randint(120, 130, (rows, hd // 32), generator=g)
                             .to(torch.uint8).view(torch.float8_e8m0fnu))
        tr = ThreadTransport.group(W)
        shards = []
        for r in range(W):
            t = EngramTable(rows, hd, shard=(r, W))
            hi = min(t.hi, rows)
            with torch.no_grad():
                t.weight[: hi - t.lo].copy_(full.weight[t.lo:hi])
                t.scale[: hi - t.lo].copy_(full.scale[t.lo:hi])
            shards.append(EngramExchange(tr[r], t))
        asks = [torch.randint(0, rows, (n, 4), generator=g) for n in (7, 0, 12)]
        got = [None] * W

        def run(r):
            got[r] = shards[r](asks[r])
        ths = [threading.Thread(target=run, args=(r,)) for r in range(W)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        for r in range(W):
            self.assertTrue(torch.equal(got[r], full(asks[r])), f"rank {r}")


@unittest.skipIf(torch is None, "torch not installed")
class Lockstep(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_weights import SyntheticCheckpoint
        from deepseek_v41_reference import tiny_hf_config
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
        sc = SyntheticCheckpoint("test_from_a_mapping")
        sc.setUp()
        self.ckpt = sc.ckpt
        self.cfg = V41Config.from_dict(tiny_hf_config())
        self.hasher = NgramHasher(EngramLayout.from_config(self.cfg),
                                  list(range(self.cfg.vocab_size)), 2, self.cfg.vocab_size)
        self.rec = _Recorder()
        from tnd import _ep_ops
        p1 = mock.patch.object(_ep_ops, "ep_dispatch", self.rec.ep_dispatch)
        p2 = mock.patch.object(_ep_ops, "ep_combine", self.rec.ep_combine)
        p1.start(), p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)

    def _tree(self, engram_shard):
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_weights import load_v41_state
        tree = V41Model(self.cfg, self.hasher, 1, 64, stacked_experts=True,
                        engram_shard=engram_shard)
        load_v41_state(tree, self.ckpt, self.ckpt.__getitem__)
        for blk in tree.layers:
            blk.ffn.attach_ep_dispatcher(object())
            # one process stands in for every rank: run the MoE exchange at
            # EP=1 so the rig sees each rank's dispatches (`V4MoE._forward_ep`)
            blk.ffn._ep_force_exchange = True
        return tree

    def _batch(self, rows, T):
        """rows: [(tokens, start, block-table row)] -> a flat batch padded with
        one-token pad rows (slot -1) to T tokens, and the pad row indices."""
        toks, pos, sm, bts, qsl, pads = [], [], [], [], [0], []
        for t, start, bt in rows:
            n = t.numel()
            toks.append(t)
            pos.append(torch.arange(start, start + n))
            sm.append(torch.tensor([int(bt[p // BS]) * BS + p % BS for p in range(start, start + n)]))
            bts.append(bt)
            qsl.append(qsl[-1] + n)
        while qsl[-1] < T:
            pads.append(len(bts))
            toks.append(torch.zeros(1, dtype=torch.int64))
            pos.append(torch.zeros(1, dtype=torch.int64))
            sm.append(torch.tensor([-1]))
            bts.append(torch.full((4,), -1, dtype=torch.int32))
            qsl.append(qsl[-1] + 1)
        return (torch.cat(toks), torch.cat(pos), torch.cat(sm), torch.stack(bts),
                torch.tensor(qsl), frozenset(pads))

    def test_ranks_agree_and_real_rows_match_a_lone_run(self):
        calls, runners, want, got = self._scenario(one_forward=False)
        k = self.cfg.n_activated_experts
        L = self.cfg.n_layers
        # step 1: 2 forwards at T=14; step 2: 1 forward at T=2
        self.assertEqual(calls[0], [14 * k] * (2 * L) + [2 * k] * L)
        self._check(calls, runners, want, got)

    def test_one_forward_per_step_makes_one_dispatch_per_layer(self):
        """TND_V41_ONE_FORWARD=1 (serving plan Phase D): rank 1's two prompts no longer
        cost every rank two forwards. Each rank dispatches once per layer per step, at
        the convoy's padded T, and the real rows still match the lone runs."""
        with mock.patch.dict(os.environ, {"TND_V41_ONE_FORWARD": "1"}):
            calls, runners, want, got = self._scenario(one_forward=True)
        k = self.cfg.n_activated_experts
        L = self.cfg.n_layers
        self.assertEqual(calls[0], [14 * k] * L + [2 * k] * L)
        self._check(calls, runners, want, got)

    def _check(self, calls, runners, want, got):
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[1], calls[2])
        ex = [sum(e.calls for e in runners[r].model.engram_lookup.values()) for r in range(W)]
        self.assertEqual(len(set(ex)), 1, ex)
        for r, (p1, nxt, p2) in want.items():
            lg1, q1 = got[r][0]
            lg2, _q2 = got[r][1]
            for i in range(len(p1)):
                torch.testing.assert_close(lg1[int(q1[i + 1]) - 1], p1[i], rtol=0, atol=1e-5)
                self.assertEqual(int(lg1[int(q1[i + 1]) - 1].argmax()), int(nxt[i]))
                torch.testing.assert_close(lg2[i], p2[i], rtol=0, atol=1e-5)

    def _scenario(self, one_forward: bool):
        """The two convoy steps; the lone runs are always the per-row path."""
        from tnd._ep_runner import EpLockstepPlan
        from tnd.models.deepseek_v41_engram_ep import EngramExchange, ThreadTransport
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        g = torch.Generator().manual_seed(9)
        V = self.cfg.vocab_size
        seqs = {r: [torch.randint(0, V, (n,), generator=g) for n in lens]
                for r, lens in {0: [12], 1: [9, 5], 2: []}.items()}
        bt = {0: [torch.tensor([1, 2, 3, 4], dtype=torch.int32)],
              1: [torch.tensor([5, 6, 7, 8], dtype=torch.int32),
                  torch.tensor([9, 10, 11, 12], dtype=torch.int32)], 2: []}

        # ---- the lone runs: each rank's real rows, whole Engram tables, no lockstep
        want = {}
        for r in range(W):
            if not seqs[r]:
                continue
            lone = V41PagedRunner(self._tree((0, 1)), num_blocks=16, block_size=BS)
            self.rec.local.rank = -1
            lone_env = mock.patch.dict(os.environ, {"TND_V41_ONE_FORWARD": "0"})
            lone_env.start()
            toks, pos, sm, bts, qsl, _ = self._batch(
                [(s, 0, b) for s, b in zip(seqs[r], bt[r])], 0)
            with torch.inference_mode():
                lg = lone(toks, pos, slot_mapping=sm, block_table=bts, query_start_loc=qsl)
            p1 = [lg[int(qsl[i + 1]) - 1] for i in range(len(seqs[r]))]
            nxt = [x.argmax().view(1) for x in p1]
            toks, pos, sm, bts, qsl, _ = self._batch(
                [(t, s.numel(), b) for t, s, b in zip(nxt, seqs[r], bt[r])], 0)
            with torch.inference_mode():
                lg = lone(toks, pos, slot_mapping=sm, block_table=bts, query_start_loc=qsl)
            want[r] = (p1, nxt, [lg[i] for i in range(len(seqs[r]))])
            lone_env.stop()

        # ---- the convoy: three ranks, Engram split three ways
        tr = ThreadTransport.group(W)
        runners = []
        for r in range(W):
            tree = self._tree((r, W))
            tree.engram_lookup = {blk.role.layer: EngramExchange(tr[r], blk.engram.embed)
                                  for blk in tree.layers if blk.engram is not None}
            runners.append(V41PagedRunner(tree, num_blocks=16, block_size=BS))
        self.rec.calls.clear()
        got = {r: [None, None] for r in range(W)}
        errors = []

        def step(r, k, batch, plan):
            try:
                self.rec.local.rank = r
                toks, pos, sm, bts, qsl, _ = batch
                runners[r].set_ep_lockstep(plan)
                with torch.inference_mode():
                    lg = runners[r](toks, pos, slot_mapping=sm, block_table=bts, query_start_loc=qsl)
                got[r][k] = (lg, qsl)
            except Exception as e:  # noqa: BLE001 - surfaced below
                errors.append((r, e))

        def run_step(k, batches, plan_of):
            ths = [threading.Thread(target=step, args=(r, k, batches[r], plan_of(batches[r])))
                   for r in range(W)]
            [t.start() for t in ths]
            [t.join(timeout=120) for t in ths]
            self.assertFalse(errors, errors)

        b1 = {r: self._batch([(s, 0, b) for s, b in zip(seqs[r], bt[r])], 14) for r in range(W)}
        run_step(0, b1, lambda b: EpLockstepPlan(14, 2, False, True, b[5]))
        b2 = {r: self._batch([(t, s.numel(), b) for t, s, b in
                              zip(want[r][1] if r in want else [], seqs[r], bt[r])], 2)
              for r in range(W)}
        run_step(1, b2, lambda b: EpLockstepPlan(2, 0, True, False, b[5]))

        return [self.rec.calls[r] for r in range(W)], runners, want, got


if __name__ == "__main__":
    unittest.main()
