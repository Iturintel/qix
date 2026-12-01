"""R4 and R5 of DEC-1 (the decode step's launch count), on the CPU.

R4. The fused decode feed (`v4_decode_fused.compressor_step`) ends with the
key-coverage mark `V4PagedCompressor._mark_indexer_keyed_planned`: three
launches (full_like, where, index_fill_). It ran once per arena per LAYER, 62
calls on V4-Flash. The plan does not depend on the layer, so the mark now runs
once per arena per step: the first layer spends the plan's ``mark_once`` list.
Under MTP (``groups > 1``) each row group gets its own sub-plan (`plan_rows`),
and every sub-plan shares that one list, so group 0 marks the later groups'
rows too. Pinned here: one ``index_fill_`` per arena per step, with groups 1
and 2, and coverage bits equal to what the torch path leaves (`write_planned`
marks per layer and per group).

The fused step is CUDA-only, so its Triton launch is a no-op here, as in
test_v4_fused_decode_key_coverage.py. What is under test is the bookkeeping
around it. The selection is live (index_topk=2), so the decode step's own
coverage guard would also raise on an unmarked block.

R5. The stack's window list (`decode_step_paged`) and the plan's masked flat-id
list (`planned_flat_ids`) reach the split attention kernel as int32, its index
type, so the kernel wrapper's ``.to(int32)`` launches nothing. ``attn_sink`` is
an fp32 parameter, so ``sink.float()`` launches nothing either. The indexer
lane's plan is never attended, so its caller asks for the flat ids with
``masked=False`` and the masked list (full_like, where, cast) is not built.

Mutation notes (each was run by hand):
  * `_mark_indexer_keyed_planned`: delete ``once.clear()`` -> every layer marks
    again: test_one_fill_per_arena_per_step fails.
  * `_mark_indexer_keyed_planned`: mark the call's own rows instead of ``once``
    -> the closes of row group 1 are never marked: test_bits_match_the_torch_path
    (groups=2) fails, and so does the decode's coverage guard.
  * `deepseek_v4_stack.py` window list or `planned_flat_ids`: drop
    ``.to(torch.int32)`` -> test_attention_lists_are_int32 fails.
  * `planned_flat_ids`: drop ``masked and`` -> test_lane_plan_skips_the_masked_list
    fails.
"""
from __future__ import annotations

import collections
import contextlib
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from test_v4_decode_indexer import BS, CFG, VOCAB  # noqa: E402
from tnd.kernels import v4_decode_fused  # noqa: E402
from tnd.kernels import v4_sparse_attn_split as split  # noqa: E402
from tnd.models import deepseek_v4_attention as att  # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor  # noqa: E402
from tnd.models.deepseek_v4_paged_window import V4PagedWindow  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402

# Two layers per arena, so the memo has a layer to skip.
CFG2 = dict(CFG, compress_ratios=[0, 4, 128, 4, 128, 0], num_hidden_layers=5)
# A 124-token prompt closes CSA entries 0..30 (block 0) and no HCA entry. The
# decode then closes HCA entry 0 at position 127 (block 0) and CSA entry 32 at
# 131 (block 1): blocks no write has marked yet.
PROMPT = 124
ROWS = ([1, 2], [3, 4])          # each sequence's two blocks; block 0 unused
TRASH, NB = 5, 6


def stack_for(device="cpu", dtype=torch.float32):
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG2), max_seq_len=512,
                         dtype=dtype).to(device).stack


def arenas(stack, device="cpu", dtype=torch.float32):
    """A window and the compressor arenas, both prompts prefilled."""
    hd = CFG2["head_dim"]
    win = V4PagedWindow(len(stack.blocks), NB, BS, hd, device=device, dtype=dtype, fp8=False)
    comps = {r: V4PagedCompressor(n, NB, BS, r, hd, device=device, dtype=torch.float32,
                                  entry_dtype=dtype)
             for r, n in stack.ratio_counts.items() if r}
    for c in comps.values():
        c.trash_block = TRASH                 # as the runner sets it; the lane inherits it
    for row in ROWS:
        ids = torch.tensor([[(i * 7 + row[0]) % VOCAB for i in range(PROMPT)]], device=device)
        slots = torch.tensor([row[p // BS] * BS + p % BS for p in range(PROMPT)], device=device)
        stack.prefill_paged(ids, win, torch.tensor(row, dtype=torch.int32, device=device),
                            slots, comps=comps)
    return win, comps


def decode(stack, win, comps, p, groups, device="cpu"):
    """One step: row group g holds every sequence at position p + g."""
    pos = [p + g for g in range(groups) for _ in ROWS]
    rows = [row for g in range(groups) for row in ROWS]
    slots = [r[q // BS] * BS + q % BS for r, q in zip(rows, pos)]
    stack.decode_step_paged(torch.tensor([[q % VOCAB] for q in pos], device=device), win,
                            torch.tensor(rows, dtype=torch.int32, device=device),
                            torch.tensor(pos, device=device), torch.tensor(slots, device=device),
                            comps=comps, groups=groups)


def keyed_arenas(comps):
    """name -> arena, the indexer lane included (created by the prefill)."""
    out = {f"ratio {r}": c for r, c in comps.items()}
    out["index lane"] = comps[4].indexer_lane
    return out


class Fills(TorchDispatchMode):
    """Counts `index_fill_` by the data pointer of the tensor it fills."""

    def __init__(self):
        super().__init__()
        self.by_ptr = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket is torch.ops.aten.index_fill_:
            self.by_ptr[args[0].data_ptr()] += 1
        return func(*args, **(kwargs or {}))


class _NoLaunch:
    def __getitem__(self, grid):
        return lambda *args, **kwargs: None


@contextlib.contextmanager
def fused_feed_on_cpu():
    """The decode feed takes `compressor_step` with its Triton launch a no-op."""
    with mock.patch.object(att, "_fused_ok", lambda c, comp=None: True), \
         mock.patch.object(v4_decode_fused, "_compressor_step_kernel", _NoLaunch(),
                           create=True):
        yield


STEPS = {1: range(PROMPT, PROMPT + 8), 2: range(PROMPT, PROMPT + 8, 2)}


class MarkOncePerArenaPerStepTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.stack = stack_for()

    def _run(self, groups, fused, count=False):
        win, comps = arenas(self.stack)
        per_step = []
        for p in STEPS[groups]:
            fills = Fills()
            with (fused_feed_on_cpu() if fused else contextlib.nullcontext()), \
                 (fills if count else contextlib.nullcontext()):
                decode(self.stack, win, comps, p, groups)
            per_step.append({name: fills.by_ptr[a._indexer_keyed.data_ptr()]
                             for name, a in keyed_arenas(comps).items()})
        return comps, per_step

    def test_one_fill_per_arena_per_step(self):
        for groups in (1, 2):
            with self.subTest(groups=groups):
                _, per_step = self._run(groups, fused=True, count=True)
                for counts in per_step:
                    self.assertEqual(counts, dict.fromkeys(counts, 1))

    def test_bits_match_the_torch_path(self):
        _, pre = arenas(self.stack)
        self.assertFalse(bool(pre[128]._indexer_keyed[1]))
        self.assertFalse(bool(pre[4].indexer_lane._indexer_keyed[2]))
        for groups in (1, 2):
            with self.subTest(groups=groups):
                got, _ = self._run(groups, fused=True)
                ref, _ = self._run(groups, fused=False)
                for name, a in keyed_arenas(got).items():
                    b = keyed_arenas(ref)[name]
                    # the trash block absorbs the fused path's open rows
                    self.assertTrue(torch.equal(a._indexer_keyed[:TRASH],
                                                b._indexer_keyed[:TRASH]), name)
                # The decode closed into blocks the prompt never reached.
                self.assertTrue(bool(got[128]._indexer_keyed[1]))     # HCA entry 0
                self.assertTrue(bool(got[4].indexer_lane._indexer_keyed[2]))  # CSA entry 32


class AttentionListsAreInt32Test(unittest.TestCase):

    def test_attention_lists_are_int32(self):
        """On the CPU the split route is off; turned on, the kernel wrapper falls
        back to its torch twin, which sees the lists the CUDA kernel would."""
        stack = stack_for()
        win, comps = arenas(stack)
        for p in range(PROMPT, 128):          # HCA entry 0 closes at 127
            decode(stack, win, comps, p, groups=1)
        seen = []
        real = split.sparse_attn_2src

        def spy(q, tab1, idx1, tab2, idx2, sink, *a, **k):
            seen.append((idx1.dtype, None if idx2 is None else idx2.dtype, sink.dtype))
            out = real(q, tab1, idx1, tab2, idx2, sink, *a, **k)
            # an int32 list attends exactly as the int64 one did
            ref = split.sparse_attn_2src_torch(
                q, tab1, idx1.long(), tab2, None if idx2 is None else idx2.long(), sink,
                a[0] if a else k.get("scale"))
            self.assertTrue(torch.equal(out, ref))
            return out

        with mock.patch.object(att, "use_split_kernel", lambda t: True), \
             mock.patch.object(split, "sparse_attn_2src", spy):
            decode(stack, win, comps, 128, groups=1)
        ratios = CFG2["compress_ratios"][:len(stack.blocks)]
        self.assertEqual(len(seen), len(ratios))
        for r, (i1, i2, s) in zip(ratios, seen):
            self.assertEqual(i1, torch.int32, f"window list, ratio {r}")
            self.assertEqual(s, torch.float32)
            if r == 0:
                self.assertIsNone(i2)
            elif r == 128:
                # the planned list (`flat_ids_masked`); a CSA layer here
                # attends its SELECTED entries instead, R2's list
                self.assertEqual(i2, torch.int32, "planned flat ids")

    def test_lane_plan_skips_the_masked_list(self):
        stack = stack_for()
        _, comps = arenas(stack)
        plan = comps[4].plan(torch.tensor(ROWS, dtype=torch.int32),
                             torch.tensor([PROMPT, PROMPT]))
        ids, valid = comps[4].planned_flat_ids(plan, masked=False)
        self.assertGreater(ids.shape[-1], 0)
        self.assertNotIn("flat_ids_masked", plan)
        # an attending caller of the same plan still gets its list, once
        ids2, _ = comps[4].planned_flat_ids(plan)
        self.assertIs(ids2, ids)
        self.assertTrue(torch.equal(plan["flat_ids_masked"],
                                    torch.where(valid, ids, -1).to(torch.int32)))


if __name__ == "__main__":
    unittest.main()
