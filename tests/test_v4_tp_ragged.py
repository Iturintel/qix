"""The ragged step under tensor parallelism with data-parallel attention (A1 of
, F1 of), on the CPU.

Two rank models (world 2, `TND_V4_TP_DPA=1`, sequence parallel) run the same
step as one full model through `V4ForCausalLM.forward` with `TND_V4_RAGGED=1`:
the history of each mix first (per-kind steps), then the mixed step as ONE
ragged forward per rank. Pinned: every rank's sampled logits equal the full
model's; every rank's arenas (window, entries, rings, indexer keys) equal the
full model's, since the feeds run on every row; under F1 no indexer id is
gathered (the only all-gathers are the stream's and the two per layer around
the attention and the MoE)."""
from __future__ import annotations

import copy
import os
import sys
import threading
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import test_v4_chunk_prefill_road as road  # noqa: E402
import test_v4_ragged_forward as rf  # noqa: E402
import test_v4_tp as tpt  # noqa: E402
from tnd.config import v4_tp_shard  # noqa: E402
from tnd.models.deepseek_v4_weights import tp_slice_state_dict  # noqa: E402

WORLD = 2


def _forward(m, rows):
    """`rf._step` without the env patch (the env is set once around the threads)."""
    ids, pos, sl, bt, qsl = [], [], [], [], [0]
    for seq, lo, hi in rows:
        blk = rf._blocks(seq)
        ids += rf.TOKS[seq][lo:hi]
        for p in range(lo, hi):
            pos.append(p)
            sl.append(blk[p // rf.BS] * rf.BS + p % rf.BS)
        bt.append(blk)
        qsl.append(qsl[-1] + hi - lo)
    nd = sum(1 for _, lo, hi in rows if hi - lo == 1)
    t = torch.tensor
    with torch.no_grad():
        out = m(t(ids), t(pos), kv_cache=rf._Cache(), slot_mapping=t(sl), block_table=t(bt),
                query_start_loc=t(qsl), num_decodes=nd, num_prefills=len(rows) - nd,
                max_seq_len=max(hi for _, _, hi in rows))
    return out, [q - 1 for q in qsl[1:]]


def _pair(name, full):
    """Two rank models of ``full`` under DPA, bound to one thread group."""
    import types
    stacks = []
    for r in range(WORLD):
        with tpt._Env(TND_TP_WORLD_SIZE=str(WORLD), TND_TP_RANK=str(r), TND_V4_TP_DPA="1"):
            tp = v4_tp_shard(types.SimpleNamespace(**road.CFG))
            m = road._model()
        m.load_state_dict(tp_slice_state_dict(full.state_dict(), tp), strict=True)
        m.eval()
        stacks.append(m)
    group = tpt._PairGroup(WORLD)
    for r, m in enumerate(stacks):
        m.stack.attach_tp_group((group, r), tpt._reduce_via, reduce_scatter_sum=tpt._rs_via,
                                all_gather_rows=tpt._ag_via, sequence_parallel=True,
                                world=WORLD, rank=r)
        assert m.stack._sp.dp_attention
    return stacks, group


def _threads(stacks, group, rows):
    outs, errs = [None] * WORLD, [None] * WORLD

    def run(r):
        try:
            outs[r] = _forward(stacks[r], rows)
        except BaseException as e:            # noqa: BLE001 -- surfaced below
            errs[r] = e
            group.barrier.abort()
    ths = [threading.Thread(target=run, args=(r,)) for r in range(WORLD)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    if any(errs):
        raise RuntimeError(f"a rank failed: {errs}")
    return outs


class RaggedUnderDpaTest(unittest.TestCase):

    def _check(self, name):
        history, rows = rf.MIXES[name]
        env = dict(rf.ON)
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            full = road._model()
            for h in history:
                _forward(full, h)
            stacks, group = _pair(name, full)
            for h in history:
                _threads(stacks, group, h)
            want, last = _forward(full, rows)
            group.sp_calls.clear()
            group.calls = [0] * WORLD
            outs = _threads(stacks, group, rows)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        for r in range(WORLD):
            got, last_r = outs[r]
            self.assertEqual(last, last_r)
            torch.testing.assert_close(got[last], want[last], rtol=rf.TOL, atol=rf.TOL,
                                       msg=lambda m: f"{name}: rank {r}: {m}")
            rf._assert_same_arenas(self, stacks[r], full, f"{name} rank {r}")
        self.assertEqual([0, 0], group.calls, "no all-reduce under DPA")
        # per layer: one reduce-scatter (the MoE), two all-gathers (x before the
        # attention and before the MoE); the stream once; NO indexer id gather
        n_layers = len(full.stack.blocks)
        want_calls = [n_layers, 2 * n_layers + 1]
        self.assertEqual({0: want_calls, 1: want_calls}, group.sp_calls,
                         f"{name}: an indexer id gather is still issued under DPA")
        return stacks, full

    def test_chunk_and_decodes(self):
        """A 106-row chunk past index_topk (the selection is live on both CSA
        layers) and three decode rows."""
        self._check("chunk_and_decodes")

    def test_two_fresh_prompts_and_a_chunk(self):
        self._check("two_fresh_prompts_and_a_chunk")

    def test_mid_block_start(self):
        self._check("mid_block_start")

    def test_short_contexts(self):
        self._check("short_contexts")


if __name__ == "__main__":
    unittest.main()
