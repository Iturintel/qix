"""MTP speculative state keyed per REQUEST, so it can coexist with prefix caching.

WHY THIS EXISTS. `_spec_draft` / `_spec_reject` were indexed by a sequence's
FIRST block id. That is unique only while no two live sequences share a block —
exactly what prefix caching breaks: two requests with a common prompt prefix
share that block, so one sequence's draft and reject flag overwrite the other's.
`tnd.serve` therefore refused `--mtp-speculative` together with
`--prefix-caching`, which is the one combination a throughput-and-latency
workload actually wants.

The engine's own per-request index is stable for a request's lifetime, reused
only after it finishes, and never shared between two live requests. Keying on it
removes the aliasing. Until a caller supplies it the state stays block-keyed and
`spec_slots_available` is False, so the server keeps refusing rather than
silently corrupting.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # test_v4_mtp_spec

from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402


class _M:
    """Just the speculative-state surface under test."""

    _spec_slot_space = 0

    def __init__(self, slot_space=0, n=8):
        self._spec_slot_space = slot_space
        n_slot = slot_space or n
        self._spec_draft = torch.zeros(n_slot, dtype=torch.long)
        self._spec_reject = torch.zeros(n_slot, dtype=torch.uint8)

    spec_active = True
    _spec_trash_slot = 0
    _spec_key = V4ForCausalLM._spec_key
    _need_spec_slots = V4ForCausalLM._need_spec_slots
    _spec_seed = V4ForCausalLM._spec_seed
    spec_slots_available = V4ForCausalLM.spec_slots_available
    set_spec_slot_space = V4ForCausalLM.set_spec_slot_space


class KeyChoiceTest(unittest.TestCase):

    def test_without_a_slot_space_it_falls_back_to_the_first_block(self):
        m = _M(slot_space=0)
        bt = torch.tensor([[3, 4], [5, 6]])
        self.assertTrue(torch.equal(m._spec_key(bt, None), torch.tensor([3, 5])))
        self.assertFalse(m.spec_slots_available)

    def test_slots_are_used_when_offered(self):
        m = _M(slot_space=4)
        bt = torch.tensor([[3, 4], [5, 6]])
        slots = torch.tensor([1, 2], dtype=torch.int32)
        self.assertTrue(torch.equal(m._spec_key(bt, slots), torch.tensor([1, 2])))
        self.assertTrue(m.spec_slots_available)

    def test_slots_offered_without_a_slot_space_are_ignored(self):
        """Belt and braces: the arrays are block-sized in that case, so indexing
        them by a slot would be out of range or plain wrong."""
        m = _M(slot_space=0)
        bt = torch.tensor([[3, 4]])
        self.assertTrue(torch.equal(
            m._spec_key(bt, torch.tensor([1], dtype=torch.int32)), torch.tensor([3])))

    def test_the_key_is_long_so_it_can_index(self):
        m = _M(slot_space=4)
        k = m._spec_key(torch.tensor([[0, 1]]), torch.tensor([2], dtype=torch.int32))
        self.assertEqual(torch.long, k.dtype)


class AliasingTest(unittest.TestCase):
    """THE BUG. Two sequences sharing a prefix block share a first block id."""

    def test_block_keying_aliases_two_sequences_with_a_shared_prefix(self):
        m = _M(slot_space=0, n=8)
        shared = torch.tensor([[2, 3], [2, 7]])        # both start at block 2
        m._spec_seed(shared[0:1], torch.tensor([111]))
        m._spec_seed(shared[1:2], torch.tensor([222]))
        self.assertEqual(222, int(m._spec_draft[2]),
                         "the second sequence overwrote the first -- this is why "
                         "MTP forced prefix caching off")

    def test_slot_keying_keeps_them_apart(self):
        m = _M(slot_space=4)
        shared = torch.tensor([[2, 3], [2, 7]])        # same shared prefix block
        m._spec_seed(shared[0:1], torch.tensor([111]),
                     torch.tensor([0], dtype=torch.int32))
        m._spec_seed(shared[1:2], torch.tensor([222]),
                     torch.tensor([1], dtype=torch.int32))
        self.assertEqual(111, int(m._spec_draft[0]))
        self.assertEqual(222, int(m._spec_draft[1]))

    def test_seeding_clears_only_the_seeded_rows_reject_flag(self):
        m = _M(slot_space=4)
        m._spec_reject[:] = 1
        m._spec_seed(torch.tensor([[9, 9]]), torch.tensor([5]),
                     torch.tensor([2], dtype=torch.int32))
        self.assertEqual(0, int(m._spec_reject[2]))
        self.assertEqual(1, int(m._spec_reject[3]), "another request's flag is not ours")


class MixedStepSlotTest(unittest.TestCase):
    """A spec step that carries a prompt row seeds that row's draft BY SLOT.

    `_forward_spec` runs the step's non-verify rows through `_forward_paged`
    first, then the verify rows. Until 2026-11-10 the first call dropped
    `spec_slots`, so a prompt row's seed fell back to its first block id -- an
    index into the slot-sized `_spec_draft`. Here prompt B's first block is 3
    and verifying request A owns slot 3: B's seed overwrote A's draft, and A
    then verified B's draft.
    """

    SLOT_A, BLOCKS_A = 3, [1, 2]
    SLOT_B, BLOCKS_B = 1, [3, 4]          # B's first block id == A's slot

    @staticmethod
    def _model():
        from test_v4_mtp_spec import mtp_model
        m = mtp_model()
        m.set_spec_slot_space(4)           # before the first forward builds the arenas
        return m

    @staticmethod
    def _slots(blocks, lo, hi):
        from test_v4_mtp_spec import BS
        return [blocks[p // BS] * BS + p % BS for p in range(lo, hi)]

    def _prefill(self, m, tokens, blocks, slot):
        from test_v4_mtp_spec import _Cache
        n = len(tokens)
        return m(torch.tensor(tokens), torch.arange(n), kv_cache=_Cache(),
                 slot_mapping=torch.tensor(self._slots(blocks, 0, n)),
                 block_table=torch.tensor([blocks]), query_start_loc=torch.tensor([0, n]),
                 num_prefills=1, spec_slots=torch.tensor([slot], dtype=torch.int32))

    def test_a_prompt_row_beside_a_verify_row_seeds_its_own_slot(self):
        from test_v4_mtp_spec import _Cache, VOCAB
        torch.manual_seed(11)
        prompt_a = torch.randint(0, VOCAB, (6,)).tolist()
        prompt_b = torch.randint(0, VOCAB, (5,)).tolist()

        # The oracle: B's first draft when B prefills alone.
        solo = self._model()
        self._prefill(solo, prompt_b, self.BLOCKS_B, self.SLOT_B)
        draft_b = int(solo._spec_draft[self.SLOT_B])

        m = self._model()
        tok_a = int(self._prefill(m, prompt_a, self.BLOCKS_A, self.SLOT_A)[-1].argmax())
        draft_a = int(m._spec_draft[self.SLOT_A])
        self.assertNotEqual(draft_a, draft_b, "pick another seed: equal drafts cannot "
                            "tell an overwrite from no overwrite")

        # One step: row 0 is B's whole prompt, row 1 is A's verify row
        # (A's emitted token at p, the draft placeholder at p + 1).
        p, nb = len(prompt_a), len(prompt_b)
        m(torch.tensor(prompt_b + [tok_a, 0]),
          torch.tensor(list(range(nb)) + [p, p + 1]), kv_cache=_Cache(),
          slot_mapping=torch.tensor(self._slots(self.BLOCKS_B, 0, nb)
                                    + self._slots(self.BLOCKS_A, p, p + 2)),
          block_table=torch.tensor([self.BLOCKS_B, self.BLOCKS_A]),
          query_start_loc=torch.tensor([0, nb, nb + 2]), num_prefills=2, num_decodes=0,
          max_seq_len=p + 2, spec_verify_mask=torch.tensor([False, True]), num_verify=1,
          spec_slots=torch.tensor([self.SLOT_B, self.SLOT_A], dtype=torch.int32))

        self.assertEqual(draft_a, int(m.take_spec_drafts()[0]),
                         "A verified a draft that is not its own")
        self.assertEqual(draft_b, int(m._spec_draft[self.SLOT_B]),
                         "B's first draft is not in B's slot")


class LLMPrefixCachingRuleTest(unittest.TestCase):
    """`LLM(mtp_speculative=True)` keeps the prefix cache only for a slot-keyed model."""

    @staticmethod
    def _rule(*args):
        from tnd.speculative import mtp_prefix_caching
        return mtp_prefix_caching(*args)

    def test_a_slot_keyed_model_keeps_the_cache(self):
        self.assertTrue(self._rule(True, True, _M(slot_space=4)))

    def test_a_block_keyed_model_turns_it_off(self):
        self.assertFalse(self._rule(True, True, _M(slot_space=0)))

    def test_a_model_without_the_property_turns_it_off(self):
        self.assertFalse(self._rule(True, True, object()))

    def test_without_mtp_or_without_the_cache_nothing_changes(self):
        for mtp, cache in ((False, True), (False, False), (True, False)):
            self.assertEqual(cache, self._rule(mtp, cache, _M(slot_space=0)))


class SlotSpaceTest(unittest.TestCase):

    def test_the_setter_turns_availability_on(self):
        m = _M(slot_space=0)
        self.assertFalse(m.spec_slots_available)
        m.set_spec_slot_space(16)
        self.assertTrue(m.spec_slots_available)

    def test_zero_or_none_leaves_it_off(self):
        m = _M(slot_space=0)
        for v in (0, None):
            m.set_spec_slot_space(v)
            self.assertFalse(m.spec_slots_available)


if __name__ == "__main__":
    unittest.main()
