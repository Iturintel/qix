"""V4's growing KV stored in BlockManager's blocks.

WHAT IS PAGED AND WHAT IS NOT, and why the split is where it is:

    window ring   fixed 128 entries on every layer -- 6.0 MiB per sequence, and
                  1.5 GiB at max_num_seqs=256. Bounded, so it stays a
                  per-sequence tensor: paging a fixed-size resource buys nothing
                  and costs an indirection on every step.
    compressed    grows with sequence length -- 8.33 KiB/token across the stack,
                  8.33 GiB for a 1M-token sequence. THIS is what needs block
                  management, and it now lives in the per-ratio pools, addressed
                  through the sequence's row of the block table.

THE ADDRESSING TRAP. A logical block spans `block_size` TOKENS, so at ratio r it
holds `block_size // r` ENTRIES. Compressed entry i therefore sits in logical
block `i // epb` at offset `i % epb`, and its flat slot is
`block_ids[i // epb] * epb + (i % epb)`.

The stride is `epb`, not `block_size`. Striding by block_size would address a
ratio-4 pool as though each block held 128 entries when it holds 32 -- landing
four blocks away, inside another sequence's KV, with every index still in range
and nothing raised.

THE EQUIVALENCE THAT MATTERS: paging changes storage, not arithmetic. The paged
and unpaged paths must produce identical logits, and that is asserted here.
"""
from __future__ import annotations

import os
import sys
import types  # noqa: E402
import unittest  # noqa: E402
from contextlib import ExitStack  # noqa: E402
from unittest.mock import MagicMock, patch  # noqa: E402


_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kv_cache import (  # noqa: E402
    V4PagedKVCache,
    build_v4_kv_cache,
    v4_per_token_budget,
)
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402

RATIOS = [0, 0, 4, 128, 0]
NL, DIM, HD, VOCAB, WIN = 4, 64, 32, 64, 8
CFG = dict(
    compress_ratios=RATIOS, num_hidden_layers=NL, hidden_size=DIM,
    num_attention_heads=4, head_dim=HD, qk_rope_head_dim=8, q_lora_rank=32,
    o_lora_rank=8, o_groups=2, sliding_window=WIN, vocab_size=VOCAB,
    rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=512, n_routed_experts=4,
    num_experts_per_tok=2, moe_intermediate_size=64, num_hash_layers=3,
    n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
    swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6,
    hc_eps=1e-6,
)


def model():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=256,
                         dtype=torch.bfloat16)


def cache(num_blocks=8, block_size=128):
    return V4PagedKVCache(compress_ratios=RATIOS, num_layers=NL,
                          num_blocks=num_blocks, block_size=block_size,
                          entry_width=HD, sliding_window=WIN, max_num_seqs=4,
                          dtype=torch.bfloat16, device="cpu")


class SlotArithmeticTest(unittest.TestCase):

    def test_the_stride_is_entries_per_block_not_block_size(self):
        """Striding by block_size lands in another sequence's KV, in range."""
        c = cache()
        bt = torch.tensor([5, 2, 7])
        s = c.entry_slots(4, bt, 70)                # ratio 4 -> 32 entries/block
        self.assertEqual(5 * 32 + 0, int(s[0]))
        self.assertEqual(5 * 32 + 31, int(s[31]))
        self.assertEqual(2 * 32 + 0, int(s[32]),    # next logical block
                         "entry 32 must move to the sequence's SECOND block")
        self.assertEqual(7 * 32 + 0, int(s[64]))

    def test_each_ratio_has_its_own_entries_per_block(self):
        c = cache()
        self.assertEqual(128, c.entries_per_block(0))
        self.assertEqual(32, c.entries_per_block(4))
        self.assertEqual(1, c.entries_per_block(128))

    def test_pool_sizes_scale_down_with_the_ratio(self):
        """The whole point: a ratio-128 layer needs 1/128 the slots."""
        c = cache(num_blocks=8)
        # Ratio-0 layers are window-only: no pool, no dead storage to size.
        self.assertNotIn(0, c.pools)
        self.assertEqual(8 * 32, c.flat_pool(4).shape[1])
        self.assertEqual(8 * 1, c.flat_pool(128).shape[1])

    def test_a_block_table_too_short_is_refused(self):
        c = cache()
        with self.assertRaises(IndexError) as cm:
            c.entry_slots(4, torch.tensor([5]), 70)
        self.assertIn("another sequence's KV", str(cm.exception))

    def test_zero_entries_is_empty_not_an_error(self):
        self.assertEqual(0, cache().entry_slots(4, torch.tensor([5]), 0).numel())


class EquivalenceTest(unittest.TestCase):

    def test_paged_and_unpaged_produce_identical_logits(self):
        """THE PROPERTY. Paging moves storage; it must not move arithmetic."""
        tok = torch.arange(12) % VOCAB
        pos = torch.arange(12)
        bt = torch.tensor([[3, 4]])
        qsl = torch.tensor([0, 12])
        m = model()
        paged = m(tok, pos, kv_cache=cache(), block_table=bt,
                  query_start_loc=qsl, num_prefills=1)
        m.reset()
        plain = m(tok, pos, block_table=bt, query_start_loc=qsl, num_prefills=1)
        self.assertTrue(torch.equal(paged, plain),
                        f"max diff {(paged.float()-plain.float()).abs().max():.5f}")

    def test_the_paged_path_is_actually_taken(self):
        """Guards the test above from passing because paging silently fell back."""
        m = model()
        m(torch.arange(12) % VOCAB, torch.arange(12), kv_cache=cache(),
          block_table=torch.tensor([[3, 4]]),
          query_start_loc=torch.tensor([0, 12]), num_prefills=1)
        self.assertTrue(m._states[3].paged)

    def test_entries_really_land_in_the_pool(self):
        c = cache()
        m = model()
        m(torch.arange(12) % VOCAB, torch.arange(12), kv_cache=c,
          block_table=torch.tensor([[3, 4]]),
          query_start_loc=torch.tensor([0, 12]), num_prefills=1)
        st = m._states[3].layers[2]                 # the ratio-4 layer
        self.assertGreater(st.n_compressed, 0, "no entries were produced")
        flat = c.flat_pool(4)[st._pool_row]
        slots = c.entry_slots(4, torch.tensor([3, 4]), st.n_compressed)
        self.assertGreater(float(flat[slots].abs().sum()), 0.0,
                           "the pool is still zeroed -- entries went elsewhere")


class IsolationTest(unittest.TestCase):

    def test_two_sequences_with_different_blocks_do_not_collide(self):
        """Different block tables must address disjoint pool regions."""
        c = cache()
        m = model()
        tok = torch.cat([torch.arange(12) % VOCAB, torch.arange(12) % VOCAB])
        pos = torch.cat([torch.arange(12), torch.arange(12)])
        out = m(tok, pos, kv_cache=c,
                block_table=torch.tensor([[0, 1], [5, 6]]),
                query_start_loc=torch.tensor([0, 12, 24]), num_prefills=2)
        # identical inputs, disjoint storage -> identical logits
        self.assertTrue(torch.equal(out[:12], out[12:]),
                        "sequences with identical input diverged -> storage collided")

    def test_the_window_stays_per_sequence(self):
        """It is fixed-size and bounded; paging it buys nothing."""
        c = cache()
        m = model()
        m(torch.arange(8) % VOCAB, torch.arange(8), kv_cache=c,
          block_table=torch.tensor([[2]]), query_start_loc=torch.tensor([0, 8]),
          num_prefills=1)
        st = m._states[2].layers[0]
        self.assertIsNotNone(st.window)
        self.assertEqual((1, WIN, HD), tuple(st.window.shape))
        self.assertIsNone(st.compressed, "compressed storage is the pool now")


class InitBranchTest(unittest.TestCase):
    """The model runner's V4 branch: a compress_ratios config must build the
    per-ratio cache, not the generic PagedKVCache. The generic cache has no
    index_pool, which is exactly the state that leaves V4ForCausalLM._compressors
    with no arena to bind."""

    def test_a_v4_config_builds_a_v4_cache_with_an_indexer_pool(self):
        cfg = types.SimpleNamespace(
            compress_ratios=RATIOS, num_hidden_layers=NL, head_dim=HD,
            sliding_window=WIN, index_head_dim=16,
        )
        c = build_v4_kv_cache(
            cfg, num_layers=NL, num_gpu_blocks=8, block_size=128,
            head_dim=HD, max_batch_size=4, dtype=torch.float32, device="cpu",
        )
        self.assertEqual("V4PagedKVCache", type(c).__name__)
        self.assertIsNotNone(c.index_pool,
                             "the eager lightning-indexer arena was not built")
        self.assertEqual(16, c.index_pool.shape[-1])
        # The generic FlashInfer dispatch must never fire for a V4 cache.
        self.assertIsNone(c._flashinfer_runner)

    def test_no_dead_window_no_dead_ratio0_pool_and_budget_parity(self):
        """The cache owns only arenas something reads: the window belongs to
        the runner's V4PagedWindow (build passes sliding_window=0), ratio-0
        layers are window-only (no pools[0]), and the per-token budget is
        exactly the pure-arithmetic reference the pool sizer uses."""
        cfg = types.SimpleNamespace(
            compress_ratios=RATIOS, num_hidden_layers=NL, head_dim=HD,
            sliding_window=WIN, index_head_dim=16,
        )
        c = build_v4_kv_cache(
            cfg, num_layers=NL, num_gpu_blocks=8, block_size=128,
            head_dim=HD, max_batch_size=4, dtype=torch.float32, device="cpu",
        )
        self.assertIsNone(c.window,
                          "the serving path owns the window arena; a cache "
                          "window tensor would be dead storage")
        self.assertNotIn(0, c.pools,
                         "ratio-0 layers are window-only; pools[0] was dead")
        self.assertEqual(
            v4_per_token_budget(RATIOS[:NL], head_dim=HD, index_head_dim=16,
                                dtype=torch.float32),
            c.bytes_per_token(),
            "bytes_per_token must equal v4_per_token_budget by construction")


class EarlyOutBranchTest(unittest.TestCase):
    """Drive ``BaseModelRunner.__init__``'s V4 early-out branch for real.

    InitBranchTest above exercises ``build_v4_kv_cache`` directly; a
    regression that re-orders the generic ``PagedKVCache`` path in
    ``BaseModelRunner.__init__`` ahead of the V4 early-out would fail no
    test there. This drives the ACTUAL ``__init__`` (the idiom of
    tests/test_vocab_size_plumbing.py: patch ``load_model`` with a stub
    model, keep everything else real) on CPU, so ordering changes that
    route a V4 config to the generic cache break here.

    A full-init drive is possible WITHOUT heavy stubbing because the V4
    branch is a clean early-out: load (stubbed) -> dims -> sizer (CPU ->
    static fallback) -> return before any CUDA-only work. The only other
    seam touched is ``tp_wiring_requested`` — pinned False so the test
    does not depend on the caller's env.
    """

    V4_MODEL_DTYPE = torch.bfloat16

    def _drive_init(self, kv_cache_dtype="auto"):
        from tnd.model_runner_base import BaseModelRunner

        cfg = types.SimpleNamespace(
            compress_ratios=RATIOS, num_hidden_layers=NL,
            num_attention_heads=4, head_dim=HD, hidden_size=DIM,
            sliding_window=WIN, index_head_dim=32, kv_lora_rank=None,
        )
        model = MagicMock()
        # model_dtype = next(model.parameters()).dtype — one real dtype.
        model.parameters.return_value = iter(
            [MagicMock(dtype=self.V4_MODEL_DTYPE)]
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch("tnd.model_runner_base.load_model",
                      return_value=(model, cfg))
            )
            stack.enter_context(
                patch("tnd.model_runner_base.tp_wiring_requested",
                      return_value=False)
            )
            runner = BaseModelRunner(
                model_name_or_path="stub-v4",
                dtype="auto",
                device="cpu",
                num_gpu_blocks=8,
                block_size=128,
                kv_cache_dtype=kv_cache_dtype,
            )
        return runner

    def test_v4_config_builds_v4_cache_via_the_init_early_out(self):
        runner = self._drive_init()
        # Re-ordering the generic PagedKVCache path ahead of the V4
        # early-out, or breaking the v4_ratios_sliced gate, fails here.
        self.assertEqual("V4PagedKVCache", type(runner.kv_cache).__name__)
        self.assertIsNotNone(
            runner.kv_cache.index_pool,
            "the eager lightning-indexer arena was not built by __init__",
        )
        self.assertEqual(self.V4_MODEL_DTYPE, runner.kv_cache.dtype)
        # The generic FlashInfer dispatch must never fire for a V4 cache.
        self.assertIsNone(runner.kv_cache._flashinfer_runner)

    def test_fp8_kv_dtype_is_ignored_for_v4(self):
        """``kv_cache_dtype='fp8_e4m3fn'`` must not reach the V4 pools: the
        early-out warns and keeps the arenas in the model dtype (V4 + fp8 is
        a non-goal, same call as MLA latent KV)."""
        with self.assertLogs("tnd.model_runner_base", level="WARNING") as lg:
            runner = self._drive_init(kv_cache_dtype="fp8_e4m3fn")
        self.assertTrue(
            any("fp8_e4m3fn" in m and "V4" in m for m in lg.output),
            f"the V4 early-out must warn that fp8 is ignored; got {lg.output}",
        )
        self.assertEqual(
            self.V4_MODEL_DTYPE, runner.kv_cache.dtype,
            "fp8 must be ignored for V4: the per-ratio pools run in the "
            "model dtype",
        )



if __name__ == "__main__":
    unittest.main(verbosity=2)
