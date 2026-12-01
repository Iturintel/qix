"""Unit tests for the n-gram / prompt-lookup proposer (#7 / v42).

Pure-numpy suffix-match logic — runs anywhere (no GPU). Validates that
``NgramProposer`` proposes the K tokens following the most recent earlier
occurrence of the longest matching suffix, the fallback on no match, and the
[N, K] propose() interface (drop-in for SpeculativeProposer).
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.ngram_proposer import NgramProposer  # noqa: E402


class TestNgramProposeOne(unittest.TestCase):
    def test_simple_suffix_match(self):
        # ctx ends with [7, 8]; an earlier [7, 8] is followed by [9, 10, 11].
        p = NgramProposer(num_spec_tokens=3, min_ngram=1, max_ngram=4)
        ctx = [7, 8, 9, 10, 11, 1, 2, 3, 7, 8]
        draft = p._propose_one(np.asarray(ctx))
        self.assertEqual(draft.tolist(), [9, 10, 11])
        self.assertEqual(draft.dtype, np.int32)

    def test_prefers_longest_ngram(self):
        # suffix [5,8] (n=2) and suffix [8] (n=1) both occur earlier, but the
        # longer match [4,5,8]->... wins. Here ctx ends [4,5,8]; earlier
        # [4,5,8] is followed by [99]; a lone earlier [8] is followed by [7].
        p = NgramProposer(num_spec_tokens=1, min_ngram=1, max_ngram=3)
        ctx = [4, 5, 8, 99, 0, 8, 7, 0, 4, 5, 8]
        draft = p._propose_one(np.asarray(ctx))
        # longest suffix [4,5,8] matched at idx 0 → following token is 99.
        self.assertEqual(draft.tolist(), [99])

    def test_takes_most_recent_match(self):
        # suffix [1,2] occurs twice earlier; take the LATEST occurrence's tail.
        p = NgramProposer(num_spec_tokens=2, min_ngram=1, max_ngram=2)
        ctx = [1, 2, 50, 51, 9, 1, 2, 60, 61, 9, 1, 2]
        draft = p._propose_one(np.asarray(ctx))
        # latest earlier [1,2] starts at idx 5 → following [60, 61].
        self.assertEqual(draft.tolist(), [60, 61])

    def test_pad_when_match_near_end(self):
        # earlier [3,4] at idx0 is followed by ctx[2:5]=[100,3,4] (3 real
        # tokens), one short of K=4 → pad the tail with the last ctx token (4).
        p = NgramProposer(num_spec_tokens=4, min_ngram=1, max_ngram=2)
        ctx = [3, 4, 100, 3, 4]
        draft = p._propose_one(np.asarray(ctx))
        self.assertEqual(draft.tolist(), [100, 3, 4, 4])

    def test_no_match_fallback_repeats_last(self):
        p = NgramProposer(num_spec_tokens=3, min_ngram=2, max_ngram=3)
        ctx = [1, 2, 3, 4, 5]   # no length>=2 suffix recurs
        draft = p._propose_one(np.asarray(ctx))
        self.assertEqual(draft.tolist(), [5, 5, 5])

    def test_single_token_context(self):
        p = NgramProposer(num_spec_tokens=2, min_ngram=1, max_ngram=4)
        self.assertEqual(p._propose_one(np.asarray([42])).tolist(), [42, 42])


class TestNgramProposeInterface(unittest.TestCase):
    def test_propose_shape_and_dtype(self):
        p = NgramProposer(num_spec_tokens=4)
        ctxs = [[1, 2, 3, 1, 2], [9, 9, 9, 9]]
        out = p.propose(ctxs, np.asarray([10, 11], dtype=np.int64))
        self.assertEqual(out.shape, (2, 4))
        self.assertEqual(out.dtype, np.int32)

    def test_propose_mismatch_raises(self):
        p = NgramProposer(num_spec_tokens=2)
        with self.assertRaises(ValueError):
            p.propose([[1, 2]], np.asarray([1, 2]))

    def test_lifecycle_noops(self):
        p = NgramProposer(num_spec_tokens=2)
        p.free_request(5)   # no raise
        p.reset()           # no raise

    def test_bad_config_raises(self):
        with self.assertRaises(ValueError):
            NgramProposer(num_spec_tokens=0)
        with self.assertRaises(ValueError):
            NgramProposer(num_spec_tokens=2, min_ngram=3, max_ngram=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
