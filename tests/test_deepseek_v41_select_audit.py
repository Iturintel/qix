"""DeepSeek-V4.1's fused decode selection (D2c) checked on the CPU through a torch twin,
with the parts ported from perf/v41-select-fused (df43d3e7, 6d4e484b, 36ee230b): the audit
mode, the small-config guard, the wide-row probe and the per-pass address list.

On CUDA, `V41PagedRunner._select_decode` picks each decode row's entries with
`V41Indexer.select_gathered`: the score kernel writes an int64 key per entry
(`tnd.dsa_index.low_index_key` of the bf16 score, -inf where masked) and
`topk_flat_from_keys` takes the top k as attention-arena flat ids in entry order; rows
wider than `TOPK_FLAT_MAX_KC` take FlashInfer's top-k (`topk_flat_wide`) when it runs.
The chain it replaces masks, runs ``topk`` + ``sort`` and addresses the picks.
`_fused_twin` is the fused route's arithmetic in torch, so these hold before any GPU:

1. With distinct scores the twin equals the chain on every row: empty rows, ``n_ent``
   below, at and above k, a full row, ratios 1 and 2, candidate masks from
   `select_candidate_blocks` at the smallest pool `select_fusable` allows.
2. With equal scores the twin equals the stable-sort reference (equal scores go to the
   lower entry, ``-0.0`` equals ``+0.0``); the chain picks the same scores.
3. Below `select_fusable`'s bound the twin and the chain differ, so the runner keeps the
   chain there.
4. The audit counts rows that differ, and those whose difference lies outside the entries
   tied at the k-th score; a failing call is logged at once.
5. `select_fused` reads ``TND_V41_SELECT_FUSED`` (0 / 1 / audit) and keeps the chain on
   the CPU; rows past the top-k kernel's width need the wide top-k, else the chain.
6. `_decode_flat_ids` builds one address list per pass and ratio and refuses another
   block table or entry count within the pass.

The GPU tests (`test_deepseek_v41_select_wide_gpu.py`) hold the kernels to the same
references.

    python3 -m pytest tests/test_deepseek_v41_select_audit.py -v
"""
from __future__ import annotations

import json
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.dsa_index import KEY_HI_NEG_INF, KEY_HI_POS_INF, select_key_ref  # noqa: E402
from tnd.models.deepseek_v41 import V41Config  # noqa: E402
from tnd.models.deepseek_v41_layers import select_candidate_blocks  # noqa: E402
from tnd.models.deepseek_v41_model import select_fusable  # noqa: E402
from tnd.models.deepseek_v41_paged import V41PagedRunner, _select_audit_rows, select_audit, select_fused  # noqa: E402

K = 512          # index_topk
BS = 128         # attention block size
NUM_BLOCKS = 4096
TRASH = NUM_BLOCKS


def block_table(B, W, ratio, g, device="cpu"):
    """Each row its own distinct blocks, enough for ``W`` entries at ``ratio``."""
    cols = -(-W * ratio // BS)
    return torch.stack([torch.randperm(NUM_BLOCKS, generator=g)[:cols]
                        for _ in range(B)]).int().to(device)


def entry_flat(bt, n_ent, W, ratio):
    """Attention-arena flat id of every entry ``[B, W]``, -1 at and past ``n_ent``."""
    per = BS // ratio
    B = bt.shape[0]
    j = torch.arange(W, device=bt.device).expand(B, W)
    blk = bt.long().gather(1, (j // per).clamp(max=bt.shape[1] - 1))
    return torch.where(j < n_ent.view(B, 1), blk * per + j % per, torch.full_like(j, -1))


def chain_ids(s, n_ent, cand, k, bt, ratio):
    """`_select_decode`'s chain after the scores: masks, `_topk_entries`, addresses.
    Returns ``(flat ids, masked scores, ent, keep)``."""
    B, W = s.shape
    inside = torch.arange(W, device=s.device) < n_ent.view(B, 1)
    s = s.masked_fill(~inside, float("-inf"))
    if cand is not None:
        s = s.masked_fill(~cand, float("-inf"))
    ent = V41PagedRunner._topk_entries(s, n_ent, k)
    keep = ent < n_ent.view(B, 1)
    rn = types.SimpleNamespace(block_size=BS, trash_block=TRASH)
    eb, eo = V41PagedRunner._entry_addr(rn, bt, torch.where(keep, ent, torch.full_like(ent, -1)), ratio)
    flat = eb * (BS // ratio) + eo
    return torch.where(keep, flat, torch.full_like(flat, -1)).int(), s, ent, keep


def _fused_twin(s, valid, k, bt, ratio):
    """`select_gathered` after the scores, in torch: the kernel's key of the bf16
    score (``-inf`` where not ``valid``), the top k keys in entry order, flat ids,
    -1 for a +-inf key or a block past the table."""
    key = select_key_ref(s.float(), valid)
    idx = key.topk(min(k, s.shape[-1]), dim=-1).indices.sort(dim=-1).values
    hi = key.gather(1, idx) >> 32
    per = BS // ratio
    bi = idx * ratio // BS
    ok = (hi != KEY_HI_POS_INF) & (hi != KEY_HI_NEG_INF) & (bi < bt.shape[1])
    blk = bt.long().gather(1, torch.where(ok, bi, torch.zeros_like(bi)))
    return torch.where(ok, blk * per + idx % per, torch.full_like(idx, -1)).int()


def stable_ref(s, valid, k, bt, ratio):
    """The top k by a stable descending sort (equal scores: the lower entry first),
    put in entry order; -1 where the pick's score is -inf."""
    s = s.float().masked_fill(~valid, float("-inf"))
    ent = torch.sort(s, dim=-1, descending=True, stable=True).indices[:, :k].sort(dim=-1).values
    per = BS // ratio
    blk = bt.long().gather(1, (ent // per).clamp(max=bt.shape[1] - 1))
    return torch.where(s.gather(1, ent).isfinite(), blk * per + ent % per,
                       torch.full_like(ent, -1)).int()


def distinct_bf16(B, W, g):
    """``[B, W]`` bf16 scores, all distinct within a row, both signs, no zero, subnormal
    or inf (``W`` up to 64,512)."""
    n = 0x7E00                                   # magnitudes 0x0100 .. 0x7EFF
    i = torch.stack([torch.randperm(2 * n, generator=g)[:W] for _ in range(B)])
    bits = i % n + 0x0100 - torch.where(i >= n, 0x8000, 0)   # int16 bits, sign from i >= n
    return bits.to(torch.int16).view(torch.bfloat16)


def tied_bf16(B, W, g, values=(1.0, 0.0, -0.0, -2.5)):
    """``[B, W]`` bf16 scores drawn from a few values: ties everywhere."""
    v = torch.tensor(values, dtype=torch.bfloat16)
    return v[torch.randint(len(values), (B, W), generator=g)]


def candidates(n_ent, W, topk_blocks, block_size, g):
    """Layer 20's candidate mask ``[B, W]`` from its own scores."""
    B = n_ent.shape[0]
    s20 = distinct_bf16(B, W, g)
    inside = torch.arange(W) < n_ent.view(B, 1)
    s20 = s20.masked_fill(~inside, float("-inf")).unsqueeze(1)
    return select_candidate_blocks(s20, n_ent.view(B, 1, 1), topk_blocks, block_size)[:, 0]


def _release_cfg() -> V41Config:
    with open(os.path.join(_HERE, "fixtures", "deepseek_v41", "config.json")) as fh:
        return V41Config.from_dict(json.load(fh))


def _n_ent(W):
    return torch.tensor([0, 1, K - 1, K, K + 1, W - 3, W])


class TwinEqualsChainOnDistinctScores(unittest.TestCase):
    def test_no_candidates(self):
        g = torch.Generator().manual_seed(0)
        for W in (600, 2048, 3001):
            for ratio in (1, 2):
                n_ent = _n_ent(W)
                s = distinct_bf16(len(n_ent), W, g)
                bt = block_table(len(n_ent), W, ratio, g)
                want, ms, _, _ = chain_ids(s, n_ent, None, K, bt, ratio)
                inside = torch.arange(W) < n_ent.view(-1, 1)
                got = _fused_twin(s, inside, K, bt, ratio)
                self.assertTrue(torch.equal(got, want), f"W={W} ratio={ratio}")
                self.assertTrue(torch.equal(got, stable_ref(s, inside, K, bt, ratio)))

    def test_candidates_at_the_smallest_fusable_pool(self):
        # 65 blocks of 8 = 520 = index_topk + one block: select_fusable's bound
        g = torch.Generator().manual_seed(1)
        for W in (2048, 4000):
            n_ent = _n_ent(W)
            cand = candidates(n_ent, W, 65, 8, g)
            s = distinct_bf16(len(n_ent), W, g)
            bt = block_table(len(n_ent), W, 1, g)
            want, _, _, _ = chain_ids(s, n_ent, cand, K, bt, 1)
            valid = (torch.arange(W) < n_ent.view(-1, 1)) & cand
            self.assertTrue(torch.equal(_fused_twin(s, valid, K, bt, 1), want), f"W={W}")


class EqualScores(unittest.TestCase):
    def test_twin_is_the_stable_sort_and_the_chain_picks_the_same_scores(self):
        g = torch.Generator().manual_seed(2)
        for W in (600, 2048):
            n_ent = _n_ent(W)
            s = tied_bf16(len(n_ent), W, g)
            bt = block_table(len(n_ent), W, 1, g)
            cand = candidates(n_ent, W, 65, 8, g)
            valid = (torch.arange(W) < n_ent.view(-1, 1)) & cand
            got = _fused_twin(s, valid, K, bt, 1)
            self.assertTrue(torch.equal(got, stable_ref(s, valid, K, bt, 1)), f"W={W}")
            _, ms, ent, keep = chain_ids(s, n_ent, cand, K, bt, 1)
            flat_all = entry_flat(bt, n_ent, W, 1)
            for b in range(len(n_ent)):
                picked = torch.isin(flat_all[b], got[b][got[b] >= 0].long())
                mine = ms[b][picked].float().sort().values
                theirs = ms[b][ent[b][keep[b]]].float()
                theirs = theirs[theirs.isfinite()].sort().values
                self.assertTrue(torch.equal(mine, theirs), f"W={W} row {b}")


class TheLoadGuard(unittest.TestCase):
    def test_the_release_config_is_fusable(self):
        self.assertTrue(select_fusable(_release_cfg()))

    def test_one_block_short_is_not_and_there_the_routes_differ(self):
        cfg = _release_cfg()
        self.assertFalse(select_fusable(types.SimpleNamespace(
            candidate_topk_blocks=64, candidate_block_size=8, index_topk=cfg.index_topk)))
        # 64 blocks of 8: 63 full + the newest with 5 = 509 finite < 512. Every -inf
        # entry lies inside the row, so the chain keeps three of them with real
        # addresses; the twin writes -1.
        g = torch.Generator().manual_seed(3)
        W = 2045
        n_ent = torch.tensor([W])
        cand = candidates(n_ent, W, 64, 8, g)
        s = distinct_bf16(1, W, g)
        bt = block_table(1, W, 1, g)
        want, _, _, _ = chain_ids(s, n_ent, cand, K, bt, 1)
        valid = (torch.arange(W) < n_ent.view(-1, 1)) & cand
        got = _fused_twin(s, valid, K, bt, 1)
        self.assertEqual(int((want >= 0).sum()), K)
        self.assertEqual(int((got >= 0).sum()), 509)


_AUDIT_S = torch.tensor([[5, 4, 4, 4, 1, 0, 0, 0]], dtype=torch.bfloat16)   # k = 3: tie at 4


class AuditCounts(unittest.TestCase):
    def _rows(self, fused_ids):
        """The chain picks entries 0, 1, 2; entry j sits at flat id 100 + j; ids are given
        as entry numbers (-1 = none, 999 = an address outside the row)."""
        ent = torch.tensor([[0, 1, 2]])
        keep = torch.ones_like(ent, dtype=torch.bool)
        flat_all = torch.arange(8).view(1, 8) + 100
        f = torch.tensor([fused_ids])
        fused = torch.where(f >= 0, f + 100, f).int()
        return tuple(int(v) for v in _select_audit_rows(_AUDIT_S, ent, keep, fused, flat_all, 3))

    def test_equal_ids(self):
        self.assertEqual(self._rows([0, 1, 2]), (0, 0, 0))

    def test_a_difference_inside_the_tie(self):
        self.assertEqual(self._rows([0, 1, 3]), (1, 0, 0))

    def test_a_difference_outside_the_tie(self):
        self.assertEqual(self._rows([0, 1, 4]), (1, 1, 0))

    def test_a_duplicate_is_malformed(self):
        self.assertEqual(self._rows([0, 1, 1])[2], 1)

    def test_a_missing_pick_is_malformed(self):
        self.assertEqual(self._rows([0, 1, -1])[2], 1)

    def test_a_foreign_address_is_malformed(self):
        self.assertEqual(self._rows([0, 1, 899])[2], 1)

    def test_no_difference_on_the_twin(self):
        # padded and empty rows included: their -1s are required, not missing picks
        g = torch.Generator().manual_seed(4)
        W = 2048
        n_ent = _n_ent(W)
        s = distinct_bf16(len(n_ent), W, g)
        bt = block_table(len(n_ent), W, 1, g)
        _, ms, ent, keep = chain_ids(s, n_ent, None, K, bt, 1)
        fused = _fused_twin(s, torch.arange(W) < n_ent.view(-1, 1), K, bt, 1)
        got = _select_audit_rows(ms, ent, keep, fused, entry_flat(bt, n_ent, W, 1), K)
        self.assertEqual(tuple(int(v) for v in got), (0, 0, 0))


class AuditLog(unittest.TestCase):
    """`V41PagedRunner._audit_select` on a stand-in runner: a failing call is logged by
    that call, so a run that ends right after it still records it."""

    def _call(self, fused_entries):
        from tnd.models import deepseek_v41_paged as P
        rn = types.SimpleNamespace(block_size=BS, trash_block=TRASH, _select_audit={},
                                   _select_audit_steps=0, _select_audit_first=2)
        rn._entry_addr = lambda *a: V41PagedRunner._entry_addr(rn, *a)
        rn._index_flat_ids = lambda *a: V41PagedRunner._index_flat_ids(rn, *a)
        bt = torch.tensor([[7]], dtype=torch.int32)
        n_ent = torch.tensor([8])
        ent = torch.tensor([[0, 1, 2]])
        fused = (torch.tensor([fused_entries]) + 7 * BS).int()
        layer = types.SimpleNamespace(layer=24, ratio=1)
        P.V41PagedRunner._audit_select(rn, layer, _AUDIT_S, ent, torch.ones_like(ent, dtype=torch.bool),
                                       fused, bt, n_ent, 8, 3)
        return rn._select_audit

    def test_a_last_call_outside_the_tie_is_logged_at_once(self):
        with self.assertLogs("tnd.models.deepseek_v41_paged", level="WARNING") as logs:
            totals = self._call([0, 1, 4])
        self.assertIn("FAIL layer 24", logs.output[0])
        self.assertIn("1 outside the k-th tie", logs.output[0])
        self.assertEqual(totals[(1, 8, "single-block")], [1, 1, 1, 1, 0])

    def test_a_tie_only_difference_is_not_a_failure(self):
        with self.assertNoLogs("tnd.models.deepseek_v41_paged", level="WARNING"):
            totals = self._call([0, 1, 3])
        self.assertEqual(totals[(1, 8, "single-block")], [1, 1, 1, 0, 0])


class RunnerPieces(unittest.TestCase):
    def test_index_flat_ids_address_every_entry_of_the_row(self):
        rn = types.SimpleNamespace(block_size=BS, trash_block=TRASH)
        rn._entry_addr = lambda *a: V41PagedRunner._entry_addr(rn, *a)
        g = torch.Generator().manual_seed(5)
        for ratio in (1, 2):
            W = 3001
            n_ent = _n_ent(W)
            bt = block_table(len(n_ent), W, ratio, g)
            got = V41PagedRunner._index_flat_ids(rn, bt, n_ent, W, ratio, BS // ratio)
            self.assertTrue(torch.equal(got, entry_flat(bt, n_ent, W, ratio)), f"ratio={ratio}")

    def _pass_runner(self):
        """`_decode_flat_ids` on a stub runner that counts its `_index_flat_ids` builds."""
        rn = types.SimpleNamespace(block_size=BS, trash_block=TRASH, builds=0)
        rn._entry_addr = lambda *a: V41PagedRunner._entry_addr(rn, *a)

        def build(*a):
            rn.builds += 1
            return V41PagedRunner._index_flat_ids(rn, *a)

        rn._index_flat_ids = build
        rn._decode_flat_ids = lambda *a: V41PagedRunner._decode_flat_ids(rn, *a)
        return rn

    def test_a_decode_pass_builds_one_address_list_per_ratio(self):
        """V4.1-Flash's 8 selecting layers: 3 at ratio 2, 5 at ratio 1. Every layer of a
        ratio gets the ids its own build would give."""
        rn = self._pass_runner()
        g = torch.Generator().manual_seed(6)
        W = 6001
        starts = torch.tensor([0, 1, 2, 3, 1000, 4095, 5999, 6000])
        bt = block_table(len(starts), W, 1, g)
        n_ents = {ratio: (starts + 1) // ratio for ratio in (1, 2)}   # one per pass and ratio
        ctx = {"flat_ids": {}}
        for ratio in (2, 2, 2, 1, 1, 1, 1, 1):
            n_ent = n_ents[ratio]
            width = W // ratio
            got = V41PagedRunner._decode_flat_ids(rn, ctx, bt, n_ent, width, ratio, BS // ratio)
            self.assertTrue(torch.equal(got, entry_flat(bt, n_ent, width, ratio)), f"ratio={ratio}")
        self.assertEqual(rn.builds, 2)

    def test_a_new_pass_builds_again(self):
        rn = self._pass_runner()
        bt = block_table(2, 64, 1, torch.Generator().manual_seed(7))
        for starts in (torch.tensor([5, 9]), torch.tensor([6, 10])):
            ctx, n_ent = {"flat_ids": {}}, starts + 1
            for _ in range(3):
                got = V41PagedRunner._decode_flat_ids(rn, ctx, bt, n_ent, 64, 1, BS)
            self.assertTrue(torch.equal(got, entry_flat(bt, n_ent, 64, 1)))
        self.assertEqual(rn.builds, 2)

    def test_a_different_width_or_ratio_builds_its_own_list(self):
        rn = self._pass_runner()
        bt = block_table(2, 128, 1, torch.Generator().manual_seed(8))
        n_ent = torch.tensor([10, 60])
        ctx = {"flat_ids": {}}
        for width, ratio in ((64, 1), (128, 1), (64, 2), (64, 1)):
            got = V41PagedRunner._decode_flat_ids(rn, ctx, bt, n_ent, width, ratio, BS // ratio)
            self.assertTrue(torch.equal(got, entry_flat(bt, n_ent, width, ratio)))
        self.assertEqual(rn.builds, 3)

    def test_another_table_or_entry_count_in_the_same_pass_is_refused(self):
        """A list is reused only for the same block table and entry-count tensors."""
        rn = self._pass_runner()
        bt = block_table(2, 64, 1, torch.Generator().manual_seed(9))
        n_ent = torch.tensor([10, 60])
        ctx = {"flat_ids": {}}
        V41PagedRunner._decode_flat_ids(rn, ctx, bt, n_ent, 64, 1, BS)
        for other_bt, other_n in ((bt.clone(), n_ent), (bt, n_ent.clone())):
            with self.assertRaisesRegex(RuntimeError, "address list"):
                V41PagedRunner._decode_flat_ids(rn, ctx, other_bt, other_n, 64, 1, BS)
        self.assertEqual(rn.builds, 1)

    def test_torch_topk_path(self):
        from tnd.models.deepseek_v41_paged import _torch_topk_multiblock
        self.assertTrue(_torch_topk_multiblock(8, 32768))
        self.assertTrue(_torch_topk_multiblock(128, 8192))
        self.assertFalse(_torch_topk_multiblock(8, 16384))
        self.assertFalse(_torch_topk_multiblock(32, 8192))
        self.assertFalse(_torch_topk_multiblock(200, 2999))


class WideTopKProbe(unittest.TestCase):
    """`wide_topk_available` runs FlashInfer's ``top_k`` once. A kernel that imports but
    cannot load (0.6.13's prebuilt cu128 ``topk.so`` needs ``libcudart.so.12``, which a
    CUDA 13 box lacks) keeps wide rows on the chain."""

    def _available(self, probe, capturing=False):
        from tnd.kernels import v4_index_score as ks
        with mock.patch.object(ks, "_WIDE_TOPK", None), mock.patch.object(ks, "_HAS_TRITON", True), \
                mock.patch.object(ks.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(ks.torch.cuda, "is_current_stream_capturing", return_value=capturing), \
                mock.patch.object(ks, "_probe_wide_topk", probe):
            return ks.wide_topk_available(), ks.wide_topk_available()

    def test_a_top_k_that_runs_is_used(self):
        probe = mock.Mock()
        self.assertEqual(self._available(probe), (True, True))
        probe.assert_called_once()

    def test_a_top_k_that_cannot_load_keeps_the_chain(self):
        probe = mock.Mock(side_effect=RuntimeError("libcudart.so.12: cannot open shared object file"))
        with self.assertLogs("tnd.kernels.v4_index_score", level="WARNING") as logs:
            self.assertEqual(self._available(probe), (False, False))
        self.assertIn("libcudart.so.12", logs.output[0])
        probe.assert_called_once()

    def test_a_capture_does_not_decide(self):
        probe = mock.Mock()
        self.assertEqual(self._available(probe, capturing=True), (False, False))
        probe.assert_not_called()


class TheSwitch(unittest.TestCase):
    def test_the_cpu_keeps_the_chain(self):
        x = torch.zeros(1)
        for v in ("1", "0", "audit"):
            with mock.patch.dict(os.environ, {"TND_V41_SELECT_FUSED": v}):
                self.assertFalse(select_fused(x))
                self.assertEqual(select_audit(), v == "audit")

    def test_rows_past_the_top_k_kernel_width_need_the_wide_top_k(self):
        """`_select_decode` on a stub runner: the fused route (`_select_fused`) unless the
        width passes `TOPK_FLAT_MAX_KC` without FlashInfer's top-k, where the chain
        (`_index_scores`) runs."""
        from tnd.kernels.v4_index_score import TOPK_FLAT_MAX_KC
        from tnd.models import deepseek_v41_paged as P
        role = types.SimpleNamespace(layer=0, index_keys_from=1, ratio=1, candidate_source=False,
                                     uses_candidates=False)
        blk = types.SimpleNamespace(role=role, attn=types.SimpleNamespace(indexer=None))
        rn = types.SimpleNamespace(cfg=types.SimpleNamespace(index_topk=4), _select_fusable=True, keys={1: None},
                                   _select_fused=mock.Mock(return_value="fused"),
                                   _index_scores=mock.Mock(side_effect=RuntimeError("chain")))
        n_ent = torch.ones(1, dtype=torch.long)
        cases = ((TOPK_FLAT_MAX_KC, False, True), (TOPK_FLAT_MAX_KC + 1, False, False),
                 (TOPK_FLAT_MAX_KC + 1, True, True), (2 * TOPK_FLAT_MAX_KC, True, True))
        for width, wide, fused in cases:
            with mock.patch.object(P, "select_fused", return_value=True), \
                    mock.patch.object(P, "wide_topk_available", return_value=wide), \
                    mock.patch.dict(os.environ, {"TND_V41_SELECT_FUSED": "1"}):
                with self.subTest(width=width, wide=wide):
                    if fused:
                        got = P.V41PagedRunner._select_decode(rn, blk, torch.zeros(1, 1), None, None,
                                                              None, None, n_ent, width, {})
                        self.assertEqual(got, "fused")
                    else:
                        with self.assertRaisesRegex(RuntimeError, "chain"):
                            P.V41PagedRunner._select_decode(rn, blk, torch.zeros(1, 1), None, None,
                                                            None, None, n_ent, width, {})

    def test_an_unknown_value_is_refused(self):
        with mock.patch.dict(os.environ, {"TND_V41_SELECT_FUSED": "on"}):
            with self.assertRaisesRegex(ValueError, "TND_V41_SELECT_FUSED"):
                select_fused(torch.zeros(1))


if __name__ == "__main__":
    unittest.main()
