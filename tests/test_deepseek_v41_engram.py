"""DeepSeek-V4.1 Engram hash ids: TND equals the reference, bit for bit.

``tests/fixtures/deepseek_v41/engram_hash_golden.json`` was written on 2026-10-11 by
the reference ``inference/engram.py`` (``NgramHashState``) from the
DeepSeek-V4.1-Flash repository. To keep this test free of the 6.4 MB tokenizer, it
used an identity token map: raw ids below 99,092 stand for their own compressed ids.
The same run also compared, against the reference with the real tokenizer:
- the full 129,280-entry token map (99,092 compressed ids);
- the 48 primes and the multipliers;
- the hash ids of two 340-token rows over 42 calls (a prefill, a chunk, 40 decode steps).

All equal. The script is in the session log.

What this file pins without the reference:
1. The primes reproduce both tables' row counts from config.json. A wrong prime changes them.
2. Multipliers, first primes and hash ids equal the reference's golden values.
3. Hashing has no state: one call over 40 tokens, a 25/15 split, and token-by-token
   decode give the same ids.
4. Positions before the sequence start, and DEAD tokens, stop the look-back.
5. The token-map normaliser folds case and accents, and keeps a lone space distinct.

    python3 -m pytest tests/test_deepseek_v41_engram.py -v
"""
from __future__ import annotations

import json
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover - torch-free CI hosts
    torch = None

from tnd.models.deepseek_v41 import V41Config  # noqa: E402
from tnd.models.deepseek_v41_engram import (  # noqa: E402
    DEAD,
    EngramLayout,
    NgramHasher,
    compressed_token_map,
    hash_multipliers,
    is_prime,
)

_FIX = os.path.join(_HERE, "fixtures", "deepseek_v41")


def _cfg(**over) -> V41Config:
    with open(os.path.join(_FIX, "config.json")) as fh:
        raw = json.load(fh)
    raw["text_config"].update(over)
    return V41Config.from_dict(raw)


def _golden() -> dict:
    with open(os.path.join(_FIX, "engram_hash_golden.json")) as fh:
        return json.load(fh)


class Layout(unittest.TestCase):
    def test_primes_reproduce_the_table_sizes(self):
        lay = EngramLayout.from_config(_cfg())
        self.assertEqual(lay.layer_ids, (1, 14))
        sums = [sum(p for per in layer for p in per) for layer in lay.primes]
        self.assertEqual(sums, [384006168, 384016682])
        flat = [p for layer in lay.primes for per in layer for p in per]
        self.assertEqual(len(flat), 48)
        self.assertEqual(len(set(flat)), 48, "a prime was handed out twice")
        self.assertEqual(lay.n_hash_cols, 24)

    def test_first_primes_equal_the_reference(self):
        lay = EngramLayout.from_config(_cfg())
        got = [[list(p[:2]) for p in per] for per in lay.primes]
        self.assertEqual(got, _golden()["first_primes"])

    def test_a_table_size_that_disagrees_is_refused(self):
        with self.assertRaisesRegex(ValueError, "primes sum to"):
            EngramLayout.from_config(_cfg(engram_num_embeddings=[384006169, 384016682]))

    def test_no_engram_layers_is_no_layout(self):
        self.assertIsNone(EngramLayout.from_config(
            _cfg(engram_layer_ids=[], engram_num_embeddings=[])))

    def test_offsets_start_each_pair_after_the_previous_one(self):
        lay = EngramLayout.from_config(_cfg())
        off = lay.offsets()
        flat0 = [p for per in lay.primes[0] for p in per]
        self.assertEqual(int(off[0][0]), 0)
        self.assertEqual(int(off[0][1]), flat0[0])
        self.assertEqual(int(off[0][-1]) + flat0[-1], 384006168)

    def test_is_prime_matches_a_sieve(self):
        n = 20000
        sieve = [True] * n
        sieve[0] = sieve[1] = False
        for i in range(2, int(n ** 0.5) + 1):
            if sieve[i]:
                sieve[i * i::i] = [False] * len(sieve[i * i::i])
        self.assertEqual([is_prime(i) for i in range(n)], sieve)
        self.assertTrue(is_prime(16000057))
        self.assertFalse(is_prime(16000057 * 16000079))


class Multipliers(unittest.TestCase):
    def test_equal_the_reference_and_are_odd(self):
        m = hash_multipliers((1, 14), 4, 99092)
        self.assertEqual(m.tolist(), _golden()["multipliers"])
        self.assertTrue((m % 2 == 1).all())


@unittest.skipIf(torch is None, "torch not installed")
class HashIds(unittest.TestCase):
    def setUp(self):
        cfg = _cfg()
        self.lay = EngramLayout.from_config(cfg)
        ident = list(range(cfg.engram_compressed_vocab_size))
        self.h = NgramHasher(self.lay, ident, cfg.engram_pad_id, cfg.engram_compressed_vocab_size)
        self.g = _golden()
        self.ids = torch.tensor(self.g["token_ids"], dtype=torch.int64)
        self.want = torch.tensor(self.g["hash_ids"], dtype=torch.int64)

    def _run(self, start: int, end: int):
        K = self.h.lookback
        lo = max(0, start - K)
        comp = self.h.compress(self.ids[lo:end]).unsqueeze(0)
        if start < K:
            comp = torch.cat([torch.full((1, K - start), 7, dtype=torch.int64), comp], 1)
        return self.h.hash_ids(comp, start)[0]

    def test_one_call_equals_the_reference(self):
        got = self._run(0, 40)
        self.assertEqual(tuple(got.shape), (40, 2, 24))
        self.assertTrue(torch.equal(got, self.want))

    def test_the_reference_split_and_token_by_token_give_the_same_ids(self):
        split = self.g["split"]
        got = torch.cat([self._run(0, split), self._run(split, 40)])
        self.assertTrue(torch.equal(got, self.want))
        steps = torch.cat([self._run(p, p + 1) for p in range(40)])
        self.assertTrue(torch.equal(steps, self.want))

    def test_rows_of_one_batch_hash_independently(self):
        K = self.h.lookback
        comp = self.h.compress(self.ids[17 - K:25])
        both = torch.stack([comp, comp])
        got = self.h.hash_ids(both, torch.tensor([17, 17]))
        self.assertTrue(torch.equal(got[0], self.want[17:25]))
        self.assertTrue(torch.equal(got[1], self.want[17:25]))

    def test_a_dead_token_stops_the_look_back(self):
        K = self.h.lookback
        t = int(self.ids[9])
        comp = torch.tensor([[11, 12, DEAD, t]], dtype=torch.int64)  # t right after DEAD
        after_dead = self.h.hash_ids(comp, 10)[0, 0]
        at_start = self.h.hash_ids(torch.tensor([[0] * K + [t]]), 0)[0, 0]
        self.assertTrue(torch.equal(after_dead, at_start))

    def test_ids_index_inside_their_table(self):
        got = self._run(0, 40)
        for i, rows in enumerate(self.lay.num_embeddings):
            self.assertGreaterEqual(int(got[:, i].min()), 0)
            self.assertLess(int(got[:, i].max()), rows)

    def test_bad_input_is_refused(self):
        with self.assertRaises(ValueError):
            self.h.hash_ids(torch.zeros(1, 3, dtype=torch.int64), 0)  # L == 0
        with self.assertRaises(ValueError):
            self.h.compress(torch.tensor([99092]))


class TokenMap(unittest.TestCase):
    def test_case_accents_and_spaces(self):
        try:
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
        except ImportError:
            self.skipTest("tokenizers not installed")
        vocab = {"The": 0, "the": 1, "THE": 2, " ": 3, "é": 4, "e": 5, "a  b": 6, "a b": 7, "[UNK]": 8}
        tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        lookup, n = compressed_token_map(tok, len(vocab))
        self.assertEqual(lookup[0], lookup[1])
        self.assertEqual(lookup[1], lookup[2])
        self.assertEqual(lookup[4], lookup[5])
        self.assertEqual(lookup[6], lookup[7])
        self.assertNotEqual(lookup[3], lookup[1], "a lone space must not merge with text")
        self.assertEqual(n, len(set(lookup)))
        self.assertEqual(lookup[0], 0, "compressed ids are handed out in token-id order")


if __name__ == "__main__":
    unittest.main()
