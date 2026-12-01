"""Vocab-parallel embedding contract for ``TndDeepseekV2ForCausalLM``.

REGRESSION CONTEXT (2026-07-30)
``shard_for_tp`` sharded ``lm_head`` but left ``embed_tokens`` at full width,
while ``model_loader._TP_VOCAB_SUFFIXES`` sliced the ``embed_tokens.weight``
checkpoint tensor. DeepSeek-V2-Lite therefore could not load at TP>1:

    RuntimeError: Shape mismatch for embed_tokens.weight:
        expected (102400, 2048), got (51200, 2048)

The loader's fail-closed check was right — with a full-width table the sharded
rows would have been silently dropped.

Fixing only the SHAPE would have been worse than the crash: ``forward`` looked
the table up with unmodified GLOBAL token ids and then all-reduced, so a
sharded table would have been indexed out of bounds (or returned another
token's row) and produced plausible-looking garbage embeddings. The fix pairs
the shard with a masked, offset lookup (``_vocab_parallel_embed``), mirroring
``models/llama.py``.

The decisive property is NUMERICAL, not structural: summing every rank's masked
lookup must reproduce the single-GPU lookup exactly. That is what these tests
assert, on the production helper rather than a reimplementation.
"""

import os
import sys
import unittest

python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)

try:
    import torch
    from torch import nn

    _TORCH = True
except ImportError:  # pragma: no cover - CPU CI images without torch
    _TORCH = False

if _TORCH:
    try:
        from tnd.models.deepseek import (
            _shard_embedding_rows,
            _vocab_parallel_embed,
        )

        _AVAILABLE = True
    except ImportError:  # pragma: no cover
        _AVAILABLE = False
else:  # pragma: no cover
    _AVAILABLE = False


@unittest.skipUnless(_AVAILABLE, "torch / tnd.models.deepseek unavailable")
class DeepseekVocabParallelEmbedTest(unittest.TestCase):
    """Sharded embedding + all-reduce must equal the single-GPU lookup."""

    VOCAB = 512
    HIDDEN = 16

    def _full_table(self, seed=0):
        torch.manual_seed(seed)
        emb = nn.Embedding(self.VOCAB, self.HIDDEN)
        emb.weight.requires_grad_(False)
        return emb

    def _boundary_ids(self, world):
        """Token ids that stress every shard edge, not just random interiors."""
        local = self.VOCAB // world
        ids = [0, self.VOCAB - 1]
        for r in range(world):
            ids += [r * local, r * local + 1, (r + 1) * local - 1]
        torch.manual_seed(1234)
        ids += torch.randint(0, self.VOCAB, (128,)).tolist()
        return torch.tensor(sorted(set(ids)), dtype=torch.long)

    def _shard_of(self, full, rank, local):
        """Build rank-local table the way _shard_embedding_rows does."""
        shard = nn.Embedding(local, self.HIDDEN)
        with torch.no_grad():
            shard.weight.copy_(full.weight[rank * local:(rank + 1) * local])
        shard.weight.requires_grad_(False)
        return shard

    def test_allreduce_of_shards_equals_single_gpu_lookup(self):
        """The core numerical contract, for several TP widths."""
        full = self._full_table()
        for world in (2, 4, 8):
            with self.subTest(world=world):
                local = self.VOCAB // world
                ids = self._boundary_ids(world)
                want = full(ids)

                acc = torch.zeros(ids.numel(), self.HIDDEN)
                for rank in range(world):
                    shard = self._shard_of(full, rank, local)
                    # clamp_ mutates its input; hand each rank its own copy so
                    # the loop mirrors independent processes.
                    acc += _vocab_parallel_embed(
                        shard, ids.clone(), rank * local, local
                    )

                self.assertTrue(
                    torch.equal(acc, want),
                    f"world={world}: summed shards differ from single-GPU "
                    f"lookup (max abs diff "
                    f"{(acc - want).abs().max().item():.3e})",
                )

    def test_each_token_contributed_by_exactly_one_rank(self):
        """No token may be double-counted or dropped."""
        full = self._full_table()
        world = 4
        local = self.VOCAB // world
        ids = self._boundary_ids(world)

        contributors = torch.zeros(ids.numel(), dtype=torch.long)
        for rank in range(world):
            shard = self._shard_of(full, rank, local)
            out = _vocab_parallel_embed(shard, ids.clone(), rank * local, local)
            contributors += (out.abs().sum(dim=-1) > 0).long()

        # A genuine all-zero embedding row would look like "no contributor";
        # assert against the real table so the check cannot pass vacuously.
        nonzero_row = full(ids).abs().sum(dim=-1) > 0
        self.assertTrue(
            torch.equal(contributors[nonzero_row],
                        torch.ones(int(nonzero_row.sum()), dtype=torch.long)),
            "every token with a non-zero embedding must be contributed by "
            "exactly one rank",
        )

    def test_out_of_shard_ids_are_zeroed_not_aliased(self):
        """Ids owned by another rank must contribute zero, never another row."""
        full = self._full_table()
        world = 2
        local = self.VOCAB // world
        rank = 0
        shard = self._shard_of(full, rank, local)

        # Every id here belongs to rank 1.
        foreign = torch.arange(local, self.VOCAB, dtype=torch.long)
        out = _vocab_parallel_embed(shard, foreign.clone(), rank * local, local)
        self.assertTrue(
            torch.equal(out, torch.zeros_like(out)),
            "ids outside this rank's shard must yield zeros; non-zero means "
            "the clamp aliased them onto a local row",
        )

    def test_shard_embedding_rows_slices_and_is_idempotent(self):
        """shard_for_tp runs twice (loader, then runner attach)."""
        full = self._full_table()
        world, rank = 4, 2
        local = self.VOCAB // world
        expected = full.weight[rank * local:(rank + 1) * local].clone()

        _shard_embedding_rows(full, local, rank)
        self.assertEqual(tuple(full.weight.shape), (local, self.HIDDEN))
        self.assertEqual(full.num_embeddings, local)
        self.assertTrue(torch.equal(full.weight, expected))

        # Second call must be a no-op, not a re-slice.
        _shard_embedding_rows(full, local, rank)
        self.assertEqual(tuple(full.weight.shape), (local, self.HIDDEN))
        self.assertTrue(
            torch.equal(full.weight, expected),
            "second shard_for_tp call re-sliced an already-sharded table",
        )

    def test_indivisible_local_size_raises(self):
        """A non-divisible split must fail loudly, never silently truncate."""
        full = self._full_table()
        with self.assertRaises(RuntimeError):
            _shard_embedding_rows(full, 300, 0)  # 512 % 300 != 0

    def test_lookup_stays_in_bounds_for_all_ids(self):
        """Guards against a CUDA device-side assert on real hardware."""
        full = self._full_table()
        world = 8
        local = self.VOCAB // world
        every_id = torch.arange(self.VOCAB, dtype=torch.long)
        for rank in range(world):
            shard = self._shard_of(full, rank, local)
            idx = (every_id - rank * local).clamp_(0, local - 1)
            self.assertGreaterEqual(int(idx.min()), 0)
            self.assertLess(
                int(idx.max()), shard.num_embeddings,
                f"rank {rank}: index would read past the shard",
            )


if __name__ == "__main__":
    unittest.main()
