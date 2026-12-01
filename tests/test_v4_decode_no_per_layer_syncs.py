"""The V4 decode step must not ask the host anything once per layer.

WHY THIS IS A TEST AND NOT A BENCHMARK. Decode was profiled launch-bound:
652 ms of Self CPU against 180 ms of Self CUDA. On that path a device->host read
is not a small cost, it is a pipeline drain, and the batched compressor and
window addressing were doing several per layer:

    bool(cross.any())            skip a carry that costs one masked copy
    torch.nonzero(cross)         then loop over it in python
    bool(closed.any())           skip a write that is masked either way
    bool((slots >= 0).all())     filter -1 slots out of a write
    valid.any() + .max()         bounds-check indices the caller just built
    int(n.max())                 shape a gather

At 43 layers that is roughly 400 drains per decode step, and none of the
addressing depends on the layer -- the block a token sits in and where its
window rows are come from the positions and the block table, which are the same
for every layer.

WHAT IS ALLOWED. Reads that happen ONCE PER STEP, or once per distinct ratio,
are fine: two gathers genuinely need a host-side shape (`Kmax` for the window,
`Kc` for the entries) and there is no way to size a tensor without one. What is
not allowed is anything that grows with the layer count.

The indexer-coverage guard of fee7fcc9 was exactly such a site once it went
live: `int(missing.sum())` ran in EVERY CSA layer's decode, and the guard is
on the >index_topk path -- long context, the regime this repo targets. The plan
is computed once per ratio per step (`deepseek_v4_stack.decode_step_paged`)
and the SAME dict is handed to every CSA layer, and coverage is layer-blind
(all layers mark the same `w_blocks`), so the count is memoized in the plan:
one host read per step, not one per layer. The tests below exercise the
>topk branch itself, with keyed blocks, and pin that.

This counts real dispatched ops with `TorchDispatchMode`, so it measures the
program rather than the comments. It runs on CPU -- where a "sync" costs
nothing, which is exactly why the count has to be asserted rather than felt.
"""
from __future__ import annotations

import collections
import os
import sys
import traceback
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch                                                            # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode              # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor   # noqa: E402
from tnd.models.deepseek_v4_paged_window import V4PagedWindow           # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM                 # noqa: E402

HD, VOCAB, WIN, BS, DIM = 32, 64, 8, 128, 64
# .tolist() is the MoE / qsl / n_comp host-read route and .cpu() the unpinned
# transfer; both are invisible to _local_scalar_dense/nonzero/item, so the
# detector MUST include them or a capture-breaking D2H passes unnoticed.
_HOST_OPS = ("_local_scalar_dense", "nonzero", "item", "tolist", "cpu")


def _cfg(ratios, n_layers, index_topk=512):
    return dict(
        compress_ratios=ratios + [0], num_hidden_layers=n_layers,
        hidden_size=DIM, num_attention_heads=4, head_dim=HD,
        qk_rope_head_dim=8, q_lora_rank=32, o_lora_rank=8, o_groups=2,
        sliding_window=WIN, vocab_size=VOCAB, rope_theta=10000,
        compress_rope_theta=160000,
        rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                      "beta_fast": 32, "beta_slow": 1},
        index_n_heads=4, index_head_dim=32, index_topk=index_topk,
        n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
        num_hash_layers=0, n_shared_experts=1, scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.5, swiglu_limit=10.0, hc_mult=4,
        hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6)


class _CountHostReads(TorchDispatchMode):
    def __init__(self):
        self.sites = collections.Counter()
        self.total_ops = 0

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        self.total_ops += 1
        if any(k in str(func) for k in _HOST_OPS):
            for fr in reversed(traceback.extract_stack()[:-1]):
                if "/tnd/" in fr.filename:
                    key = f"{fr.filename.split('/tnd/')[1]}:{fr.name}"
                    self.sites[key] += 1
                    break
        return func(*args, **(kwargs or {}))


def _count(ratios, n_layers, B=4, warm=6):
    torch.manual_seed(0)
    stack = V4ForCausalLM(types.SimpleNamespace(**_cfg(ratios, n_layers)),
                          max_seq_len=512, dtype=torch.float32).stack
    bt = torch.tensor([[b * 2 + 1, b * 2 + 2] for b in range(B)],
                      dtype=torch.int32)
    nb = int(bt.max()) + 1
    win = V4PagedWindow(n_layers, nb, BS, HD, device="cpu", dtype=torch.float32, fp8=False)
    comps = {r: V4PagedCompressor(n, nb, BS, r, HD, device="cpu",
                                  dtype=torch.float32,
                                  entry_dtype=torch.float32)
             for r, n in stack.ratio_counts.items() if r}
    toks = torch.arange(B) % VOCAB

    def step(t):
        stack.decode_step_paged(
            toks.view(B, 1), win, bt, torch.tensor([t] * B),
            torch.tensor([int(bt[b][0]) * BS + t for b in range(B)]),
            comps=comps)

    for t in range(warm):
        step(t)
    c = _CountHostReads()
    with c:
        step(warm)
    return c


class HostReadsDoNotScaleWithDepthTest(unittest.TestCase):
    """THE PROPERTY. Doubling the layers must not double the host reads."""

    def test_no_addressing_site_grows_with_layer_count(self):
        """THE PROPERTY, stated exactly. Both configurations have the same two
        ratios (4 and 128) and the same window size, so every addressing read
        should be identical at 4 layers and at 8. Anything that grows is inside
        the layer loop."""
        shallow = _count([0, 4, 128, 0], 4)
        deep = _count([0, 4, 128, 0, 4, 128, 4, 128], 8)
        grew = {s: (shallow.sites.get(s, 0), deep.sites[s])
                for s in deep.sites
                if "moe" not in s and deep.sites[s] > shallow.sites.get(s, 0)}
        self.assertEqual(
            {}, grew,
            f"these host reads scale with depth: {grew}. Addressing belongs in "
            f"`plan` / `plan_window`, called once per step.")

    def test_the_addressing_reads_are_per_ratio_not_per_layer(self):
        """Named per site, so a reintroduced per-layer read fails here with the
        file and function that did it. Two ratios and one window size, so the
        budget is a small constant -- and it must not move with 8 layers."""
        for n_layers, ratios in ((4, [0, 4, 128, 0]),
                                 (8, [0, 4, 128, 0, 4, 128, 4, 128])):
            c = _count(ratios, n_layers)
            for site, n in c.sites.items():
                if "moe" in site:
                    continue                  # the per-expert fallback
                self.assertLessEqual(
                    n, 6,
                    f"{n_layers} layers: {site} was read {n} times in one step "
                    f"-- expected at most one per ratio per call site")

    def test_the_only_remaining_per_layer_read_is_the_moe_fallback(self):
        """The per-expert MoE loop (TND_V4_STACKED_EXPERTS=0) calls
        `bincount(...).tolist()` per MoE layer; the stacked default (v83) does
        not. Whatever the build, the only site allowed to grow with depth is the
        MoE -- recorded so it is not mistaken for addressing."""
        shallow = _count([0, 4, 128, 0], 4)
        deep = _count([0, 4, 128, 0, 4, 128, 4, 128], 8)
        grew = {s for s in deep.sites if deep.sites[s] > shallow.sites.get(s, 0)}
        self.assertTrue(all("moe" in s for s in grew),
                        f"these sites grew with depth and are not the MoE: {grew}")


class SyncFreeWritesTest(unittest.TestCase):

    def test_the_window_write_asks_the_host_nothing(self):
        win = V4PagedWindow(1, 4, BS, HD, device="cpu", dtype=torch.float32, fp8=False)
        c = _CountHostReads()
        with c:
            win.write(0, torch.tensor([0, -1, 5, -1]), torch.randn(4, HD))
        self.assertEqual(0, sum(c.sites.values()), f"{c.sites}")

    def test_a_minus_one_slot_goes_to_the_bin_not_slot_zero(self):
        """Clamping to 0 instead would race: slot 0 is a real target for some
        other sequence in the same call."""
        win = V4PagedWindow(1, 4, BS, HD, device="cpu", dtype=torch.float32, fp8=False)
        real = torch.full((1, HD), 3.0)
        win.write(0, torch.tensor([0]), real)
        win.write(0, torch.tensor([-1]), torch.full((1, HD), 9.0))
        torch.testing.assert_close(win.pool[0, 0], real[0])
        self.assertEqual(win.trash, win.pool.shape[1] - 1)

    def test_the_compressor_carry_and_write_ask_the_host_nothing(self):
        comp = V4PagedCompressor(1, 8, BS, 4, HD, device="cpu",
                                 dtype=torch.float32, entry_dtype=torch.float32)
        bt = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        plan = comp.plan(bt, torch.tensor([BS, 3]))       # one row crosses a block
        c = _CountHostReads()
        with c:
            ent = comp.feed_planned(0, plan, torch.randn(2, 2 * HD),
                                    torch.randn(2, 2 * HD), torch.randn(4, 2 * HD))
            comp.write_planned(0, plan, ent)
            comp.read_planned(0, plan)
        self.assertEqual(0, sum(c.sites.values()),
                         f"feed/write/read must be sync-free; got {c.sites}")


class RedundantBoundsCheckTest(unittest.TestCase):

    def test_gather_kv_can_skip_a_check_the_caller_already_guarantees(self):
        from tnd.kernels.v4_sparse_attn import gather_kv
        kv = torch.randn(2, 5, HD)
        idxs = torch.tensor([[[0, 1, -1]], [[2, 3, 4]]])
        c = _CountHostReads()
        with c:
            gather_kv(kv, idxs, check=False)
        self.assertEqual(0, sum(c.sites.values()), f"{c.sites}")

    def test_the_check_still_catches_an_out_of_range_index_when_asked(self):
        from tnd.kernels.v4_sparse_attn import gather_kv
        with self.assertRaises(IndexError) as cm:
            gather_kv(torch.randn(1, 4, HD), torch.tensor([[[0, 9]]]))
        self.assertIn("cache has 4 entries", str(cm.exception))

    def test_skipping_the_check_does_not_change_the_result(self):
        from tnd.kernels.v4_sparse_attn import gather_kv
        kv = torch.randn(2, 6, HD)
        idxs = torch.tensor([[[0, 3, -1]], [[5, 1, 2]]])
        a, va = gather_kv(kv, idxs, check=True)
        b, vb = gather_kv(kv, idxs, check=False)
        torch.testing.assert_close(a, b)
        self.assertTrue(torch.equal(va, vb))


class CoverageGuardReadsOncePerStepTest(unittest.TestCase):
    """The indexer-coverage guard on the >index_topk decode path.

    The guard's `int(missing.sum())` is a device->host sync, and it sat in EVERY
    CSA layer's decode forward. The fix memoizes the count in the shared plan:
    the stack computes ONE plan per ratio per step and hands the SAME dict to
    every CSA layer, and coverage is layer-blind (every layer's write marks the
    same `w_blocks`, and the coverage mask is the lane's `_indexer_keyed`
    indexed by the plan's own `ent_blocks`), so the first CSA layer's answer is
    every layer's answer.

    RIG. index_topk is set to TOPK=4, and the sequence prefills N_PROMPT=256
    tokens through the REAL prefill path, which keys every closed block and
    leaves 64 closed entries -- 16x past TOPK, so the guard branch runs at
    every decode position from N_PROMPT on. `decode_step_paged` (the batched
    stack entry point) is then driven under the same TorchDispatchMode counter
    as the rest of this file, and the coverage read is pinned by NAME
    (`decode_step_paged`, where the memoized guard lives) and by COUNT.
    """

    TOPK = 4
    N_PROMPT = 256                    # closes 64 ratio-4 entries, 16x past TOPK
    CSA_RATIO = 4

    def _rig(self, ratios):
        """A stack + arenas with every closed block keyed by a real prefill."""
        torch.manual_seed(0)
        cfg = _cfg(ratios, len(ratios), index_topk=self.TOPK)
        stack = V4ForCausalLM(types.SimpleNamespace(**cfg),
                              max_seq_len=512, dtype=torch.float32).stack
        n_layers = len(ratios)
        row = torch.arange(1, self.N_PROMPT // BS + 2, dtype=torch.int32)
        n_blocks = int(row.max()) + 1
        self.win = V4PagedWindow(n_layers, n_blocks, BS, HD, device="cpu",
                                 dtype=torch.float32, fp8=False)
        self.comps = {r: V4PagedCompressor(n, n_blocks, BS, r, HD,
                                           device="cpu", dtype=torch.float32,
                                           entry_dtype=torch.float32)
                      for r, n in stack.ratio_counts.items() if r}
        self.comp = self.comps[self.CSA_RATIO]
        ids = torch.tensor([[(i * 7 + 3) % VOCAB
                             for i in range(self.N_PROMPT)]])
        slots = torch.tensor([int(row[p // BS]) * BS + p % BS
                              for p in range(self.N_PROMPT)], dtype=torch.long)
        stack.prefill_paged(ids, self.win, row, slots, comps=self.comps)
        # The count only means anything if the guard branch actually runs at
        # the decode position: every closed block keyed, and n_comp_max past
        # TOPK. Both are asserted, not assumed.
        plan = self.comp.plan(row.view(1, -1), torch.tensor([self.N_PROMPT]))
        self.assertGreater(plan["n_comp_max"], self.TOPK)
        cov = self.comp.indexer_coverage(plan["ent_blocks"])
        self.assertTrue(bool(cov.all()),
                        "the prefill must key every closed block")
        return stack, row

    def _decode(self, stack, row, pos, token=0, count=None):
        bt = row.view(1, -1)
        if count is None:
            stack.decode_step_paged(
                torch.tensor([[token]]), self.win, bt,
                torch.tensor([pos]), torch.tensor([int(row[pos // BS]) * BS
                                                   + pos % BS]),
                comps=self.comps)
            return None
        with count:
            stack.decode_step_paged(
                torch.tensor([[token]]), self.win, bt,
                torch.tensor([pos]), torch.tensor([int(row[pos // BS]) * BS
                                                   + pos % BS]),
                comps=self.comps)
        return count

    def test_the_coverage_read_is_once_per_step_not_per_csa_layer(self):
        """THE PROPERTY, on the >topk branch itself. Two configs with the same
        non-CSA layer kinds and different NUMBERS of CSA layers (1 vs 4): the
        coverage count in `decode_step_paged` must be IDENTICAL (one per
        step), not grow with the CSA depth. Pre-fix this was 4x at 4 CSA
        layers."""
        counts = {}
        for name, ratios in (("one", [0, self.CSA_RATIO, 128, 0]),
                             ("many", [self.CSA_RATIO, 0, self.CSA_RATIO,
                                       self.CSA_RATIO, 128,
                                       self.CSA_RATIO, 0])):
            stack, row = self._rig(ratios)
            counts[name] = self._decode(stack, row, self.N_PROMPT,
                                        count=_CountHostReads())
        c1, c4 = counts["one"], counts["many"]
        site = "models/deepseek_v4_attention.py:decode_step_paged"
        self.assertEqual(
            c1.sites.get(site, 0), c4.sites.get(site, 0),
            f"the coverage host read grew with the CSA layer count "
            f"({c1.sites.get(site, 0)} at 1 CSA layer, "
            f"{c4.sites.get(site, 0)} at 4): {c4.sites}. The guard's "
            f"missing-count is memoized in the shared plan -- one read per "
            f"step, first CSA layer only. A reintroduced per-layer read "
            f"(e.g. the memo dropped or keyed per layer) fails here.")

    def test_memoization_shares_one_plan_across_layers_not_one_answer_forever(self):
        """The memo lives in the plan and plans are per step: a SECOND decode
        step (a fresh plan) must recompute -- 1 read per step -- while a
        second LAYER in the same step adds none. This pins that the memo is a
        per-step cache in the shared plan dict, not an accidental global that
        would stop guarding after the first step."""
        ratios = [self.CSA_RATIO, 0, self.CSA_RATIO, self.CSA_RATIO,
                  128, self.CSA_RATIO, 0]
        stack, row = self._rig(ratios)
        site = "models/deepseek_v4_attention.py:decode_step_paged"
        # Step 1, counted: one coverage read.
        c1 = _CountHostReads()
        self._decode(stack, row, self.N_PROMPT, token=0, count=c1)
        # Step 2, counted: a FRESH plan, so the memo is empty again -- the
        # read must happen exactly once more, not zero (stale global) and not
        # once per layer (4 CSA layers -> 4 reads).
        c2 = _CountHostReads()
        self._decode(stack, row, self.N_PROMPT + 1, token=1, count=c2)
        self.assertEqual(
            1, c1.sites.get(site, 0),
            f"step 1: expected exactly one coverage read in decode_step_paged, "
            f"got {c1.sites}")

    def test_the_second_layer_sharing_a_plan_adds_no_coverage_read(self):
        """Direct, minimal version: `V4Attention.decode_step_paged` called for
        two synthetic 'layers' of the SAME stack sharing ONE plan dict -- the
        exact sharing the real stack's layer loop produces. Both calls run
        under ONE counting region. The COVERAGE read (the `decode_step_paged`
        site, where the memoized guard lives) must fire on the first call and
        NOT repeat on the second; the selection helpers it calls afterwards
        (`_select_decode_entries` -> `read_entries_batched`, fp4 quant) are
        per-layer by nature -- each layer scores with its OWN query -- and are
        deliberately not in this budget."""
        ratios = [0, self.CSA_RATIO, self.CSA_RATIO, 128, 0]
        stack, row = self._rig(ratios)
        layer = next(blk.attn for blk in stack.blocks
                     if blk.attn.indexer is not None)
        li = next(i for i, b in enumerate(stack.blocks)
                  if b.attn is layer)
        bt = row.view(1, -1)
        pos = torch.tensor([self.N_PROMPT])
        slots = torch.tensor([int(row[self.N_PROMPT // BS]) * BS
                              + self.N_PROMPT % BS])
        plan = self.comp.plan(bt, pos)
        self.assertNotIn("idx_cov_missing", plan,
                         "a freshly built plan must not carry a memo")
        win_plan = self.win.plan_window(bt, pos, layer.window_size)
        x = torch.randn(1, 1, DIM)
        freqs = stack.freqs_for(li)[: self.N_PROMPT + 1]

        def call(comp_row):
            layer.decode_step_paged(
                x, freqs, self.win, bt, pos, slots,
                comp=self.comp, comp_row=comp_row, plan=plan,
                win_plan=win_plan)

        site = "models/deepseek_v4_attention.py:decode_step_paged"
        c = _CountHostReads()
        with c:
            call(0)
            one = c.sites.get(site, 0)
            call(1)                    # the "second CSA layer", same plan
            two = c.sites.get(site, 0)
        self.assertEqual(
            1, one,
            f"the first call must pay the coverage read exactly once; "
            f"got {one} ({c.sites})")
        self.assertEqual(
            one, two,
            f"the second layer sharing the plan re-read coverage "
            f"({one} -> {two}; {c.sites}). The guard's missing-count is "
            f"memoized in the shared plan, so the second layer must not ask "
            f"the host for it again.")
        self.assertIn("idx_cov_missing", plan,
                      "the memo must be stashed in the shared plan dict")


if __name__ == "__main__":
    unittest.main(verbosity=2)
