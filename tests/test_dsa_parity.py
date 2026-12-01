"""DSA sparse-attention parity validation for DeepSeekMLA (GLM-5.2 path).

This suite validates the gated DSA sparse attention path in
``python/tnd/models/deepseek.py``:

* ``build_dsa_index()`` returns top-k KV indices of the expected shape.
* When ``top_k == seq_len`` the sparse attention path is mathematically
  equivalent to full prefill attention (the gathered KV set is a permutation
  of the full sequence), so the layer output matches the default full path.
* When DSA is disabled the full path is unchanged.

The tests are CPU-runnable and do not require FlashInfer, a real checkpoint,
or CUDA.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)


def _capabilities() -> tuple[bool, str]:
    try:
        import torch
        from tnd.kv_cache import MLAPagedKVCache
        import tnd.models.deepseek as ds
        return hasattr(ds, "DeepSeekMLA"), "DeepSeekMLA not found"
    except Exception as e:
        return False, f"setup error: {e}"


_OK, _SKIP_REASON = _capabilities()


def _make_config(**overrides) -> types.SimpleNamespace:
    """Tiny DeepSeek/GLM-shaped config subset that ``DeepSeekMLA`` reads."""
    ns = types.SimpleNamespace(
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        kv_lora_rank=32,
        q_lora_rank=None,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        attention_bias=False,
        first_k_dense_replace=0,
        rope_scaling=None,
        index_topk=8,
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestDsaIndex(unittest.TestCase):
    """Unit tests for ``build_dsa_index``."""

    def test_topk_shape_and_range(self):
        import torch
        from tnd.models.deepseek import build_dsa_index

        B, H, S, K, D = 2, 3, 5, 7, 4
        q = torch.randn(B, H, S, D)
        k = torch.randn(B, H, K, D)
        topk = 4
        idx = build_dsa_index(q, k, topk)

        self.assertEqual(idx.shape, (B, H, S, topk))
        self.assertTrue((idx >= 0).all())
        self.assertTrue((idx < K).all())

    def test_causal_topk_respects_position(self):
        import torch
        from tnd.models.deepseek import build_dsa_index

        # With causal=True, the first query can only select KV position 0.
        q = torch.randn(1, 1, 4, 4)
        k = torch.randn(1, 1, 4, 4)
        idx = build_dsa_index(q, k, 4, causal=True)
        # Position 0 must be selected for the first query; remaining slots are
        # padded with valid indices (future positions are masked to -inf, so
        # they are still returned by topk but receive zero attention weight).
        self.assertIn(0, idx[0, 0, 0].tolist())
        self.assertTrue((idx >= 0).all() and (idx < 4).all())
        # The last query can select all positions.
        self.assertTrue((idx[0, 0, -1] < 4).all())

    def test_topk_clipped_to_kv_length(self):
        import torch
        from tnd.models.deepseek import build_dsa_index

        q = torch.randn(1, 1, 5, 4)
        k = torch.randn(1, 1, 3, 4)
        idx = build_dsa_index(q, k, 10)
        self.assertEqual(idx.shape[-1], 3)


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestDsaSparseAttentionParity(unittest.TestCase):
    """Sparse vs full prefill attention parity inside ``DeepSeekMLA``."""

    @classmethod
    def setUpClass(cls):
        import torch
        from tnd.kv_cache import MLAPagedKVCache
        from tnd.models.deepseek import DeepSeekMLA

        cls.DeepSeekMLA = DeepSeekMLA
        cls.MLAPagedKVCache = MLAPagedKVCache
        cls.torch = torch

    def _make_layer(self, **config_overrides):
        """Build a tiny DeepSeekMLA layer with deterministic random weights."""
        torch = self.torch
        config = _make_config(**config_overrides)
        layer = self.DeepSeekMLA(config, layer_idx=0)

        # Deterministic init so full and sparse runs see the same weights.
        torch.manual_seed(42)
        for p in layer.parameters():
            if p.ndim >= 2:
                torch.nn.init.xavier_uniform_(p)
            elif p.numel() > 0:
                p.data.normal_()

        # Absorb kv_b_proj into W_UK_T / W_UV so the prefill path can use it.
        layer.process_weights_after_loading()
        return layer

    def _run_prefill(self, layer, seq_len: int, num_prefills: int = 1):
        """Run a prefill-only forward through the layer."""
        torch = self.torch
        hidden_size = layer.hidden_size
        T = seq_len * num_prefills

        hidden_states = torch.randn(T, hidden_size)
        positions = torch.arange(T, dtype=torch.int64)
        slot_mapping = torch.arange(T, dtype=torch.int64)
        seq_lens = torch.full((num_prefills,), seq_len, dtype=torch.int64)
        query_start_loc = torch.arange(0, T + 1, seq_len, dtype=torch.int64)
        block_table = torch.zeros((num_prefills, 2), dtype=torch.int64)

        kv_cache = self.MLAPagedKVCache(
            num_layers=1,
            num_blocks=4,
            block_size=16,
            kv_lora_rank=layer.kv_lora_rank,
            qk_rope_head_dim=layer.qk_rope_head_dim,
            dtype=hidden_states.dtype,
            device="cpu",
        )

        return layer(
            hidden_states,
            positions,
            kv_cache,
            slot_mapping,
            block_table,
            seq_lens,
            query_start_loc,
            num_decodes=0,
            num_prefills=num_prefills,
            max_seq_len=seq_len,
        )

    def test_dsa_disabled_runs_full_path(self):
        """With DSA disabled the prefill path is unchanged."""
        layer = self._make_layer()
        self.assertFalse(layer.dsa_enabled)
        out = self._run_prefill(layer, seq_len=8)
        self.assertEqual(out.shape, (8, layer.hidden_size))

    def test_dsa_topk_equal_seq_len_matches_full(self):
        """Sparse attention with top_k == seq_len equals full attention."""
        layer = self._make_layer(index_topk=8)
        layer.dsa_enabled = True
        layer.dsa_top_k = 8

        out_sparse = self._run_prefill(layer, seq_len=8)

        layer_full = self._make_layer(index_topk=8)
        layer_full.dsa_enabled = False
        out_full = self._run_prefill(layer_full, seq_len=8)

        self.assertEqual(out_sparse.shape, out_full.shape)
        diff = (out_sparse - out_full).abs().max().item()
        self.assertLess(diff, 1e-4, f"max-abs sparse/full diff {diff}")

    def test_dsa_topk_less_than_seq_len_runs(self):
        """Sparse attention with top_k < seq_len produces output of the right shape."""
        layer = self._make_layer(index_topk=4)
        layer.dsa_enabled = True
        layer.dsa_top_k = 4

        out = self._run_prefill(layer, seq_len=8)
        self.assertEqual(out.shape, (8, layer.hidden_size))

    def test_dsa_gated_by_env_default_off(self):
        """A freshly created layer defaults to DSA disabled."""
        layer = self._make_layer()
        self.assertFalse(layer.dsa_enabled)
        self.assertGreater(layer.dsa_top_k, 0)

    def test_dsa_gated_by_env_on(self):
        """TND_ENABLE_DSA=1 turns the sparse path on at construction."""
        from unittest import mock
        with mock.patch.dict(os.environ, {"TND_ENABLE_DSA": "1"}):
            layer = self._make_layer()
        self.assertTrue(layer.dsa_enabled)


class _SparseStub:
    """The three attributes ``_prefill_sdpa_sparse`` reads off ``self``.

    Calling the method on a stub keeps these tests about the attention maths
    and nothing else — no projections, no KV cache, no weight absorption.
    """

    def __init__(self, num_heads: int, v_head_dim: int, sm_scale: float):
        self.num_heads = num_heads
        self.v_head_dim = v_head_dim
        self.sm_scale = sm_scale


def _reference_dsa(q, k, v, top_k: int, sm_scale: float):
    """Independent fp64 oracle for one prefill sequence, written as a loop.

    ``q``/``k`` are ``[s, H, D]`` and ``v`` is ``[s, H, V]``; returns
    ``[s, H, V]``. For each (head, query) this scores only the causally legal
    KV positions, keeps the ``top_k`` best, softmaxes over exactly those and
    averages their values. No tensor tricks, so a layout or masking error in
    the implementation cannot be reproduced here by accident.
    """
    import torch

    s, H, _ = q.shape
    V = v.shape[-1]
    qd, kd, vd = q.double(), k.double(), v.double()
    out = torch.zeros(s, H, V, dtype=torch.float64)
    for h in range(H):
        for t in range(s):
            legal = list(range(t + 1))
            raw = {p: float(qd[t, h] @ kd[p, h]) for p in legal}
            chosen = sorted(legal, key=lambda p: raw[p], reverse=True)
            chosen = sorted(chosen[:min(top_k, len(legal))])
            scores = torch.tensor(
                [raw[p] * sm_scale for p in chosen], dtype=torch.float64,
            )
            weights = torch.softmax(scores, dim=0)
            for w, p in zip(weights.tolist(), chosen):
                out[t, h] += w * vd[p, h]
    return out


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestDsaSparsePrefillMath(unittest.TestCase):
    """``_prefill_sdpa_sparse`` against an independent oracle.

    The pre-existing parity tests could not see the 2026-09-22 defect: they
    only ran ``top_k == seq_len``, where every position is selected and the
    index is therefore irrelevant. Every test here uses ``top_k < seq_len`` so
    that WHICH positions get picked actually decides the answer.
    """

    S, H, D, V = 6, 2, 4, 3
    TOP_K = 3
    SM_SCALE = 0.37

    def _fixture(self):
        import torch
        from tnd.models.deepseek import DeepSeekMLA

        torch.manual_seed(7)
        q = torch.randn(self.S, self.H, self.D, dtype=torch.float64)
        k = torch.randn(self.S, self.H, self.D, dtype=torch.float64)
        v = torch.randn(self.S, self.H, self.V, dtype=torch.float64)
        qsl = torch.tensor([0, self.S], dtype=torch.int64)
        stub = _SparseStub(self.H, self.V, self.SM_SCALE)
        return DeepSeekMLA._prefill_sdpa_sparse, stub, q, k, v, qsl

    def test_matches_independent_oracle(self):
        """Sparse prefill equals a per-(head, query) fp64 reference.

        This is the test that fails on the old implementation for three
        separate reasons: the index was built from a token-major tensor (so it
        ranked HEADS, not KV positions), the gather was rank-mismatched, and
        nothing re-applied causality after selection.
        """
        fn, stub, q, k, v, qsl = self._fixture()
        got = fn(stub, q, k, v, qsl, 1, self.TOP_K)
        want = _reference_dsa(q, k, v, self.TOP_K, self.SM_SCALE)
        self.assertEqual(got.shape, want.shape)
        diff = (got - want).abs().max().item()
        self.assertLess(diff, 1e-12, f"max-abs diff vs oracle {diff}")

    def test_query_tiling_is_invariant(self):
        """Tile size changes peak memory, never the answer.

        ``_dsa_query_tile`` picks a tile from a byte budget, so a long prompt
        silently takes a different path from a short one. If the causal offset
        were dropped when scoring a tile, every tile after the first would
        attend the wrong positions and only this test would notice.
        """
        fn, stub, q, k, v, qsl = self._fixture()
        full = fn(stub, q, k, v, qsl, 1, self.TOP_K, q_tile=self.S)
        for tile in (1, 2, 4, 5):
            got = fn(stub, q, k, v, qsl, 1, self.TOP_K, q_tile=tile)
            diff = (got - full).abs().max().item()
            self.assertLess(diff, 1e-12, f"tile={tile} diff {diff}")

    def test_budget_env_bounds_the_tile(self):
        """A small TND_DSA_SCORE_BUDGET_MB forces tiling and changes nothing."""
        from unittest import mock
        from tnd.models.deepseek import _dsa_query_tile

        fn, stub, q, k, v, qsl = self._fixture()
        want = _reference_dsa(q, k, v, self.TOP_K, self.SM_SCALE)
        with mock.patch.dict(os.environ, {"TND_DSA_SCORE_BUDGET_MB": "1"}):
            # 1 MB against H=64, K=65536 is well under one query's worth.
            self.assertEqual(1, _dsa_query_tile(64, 65536))
            got = fn(stub, q, k, v, qsl, 1, self.TOP_K)
        self.assertLess((got - want).abs().max().item(), 1e-12)

    def test_budget_env_rejects_nonsense(self):
        """A zero or negative budget is a configuration error, not a tile of 1."""
        from unittest import mock
        from tnd.models.deepseek import _dsa_query_tile

        for bad in ("0", "-4"):
            with mock.patch.dict(os.environ, {"TND_DSA_SCORE_BUDGET_MB": bad}):
                with self.assertRaises(ValueError):
                    _dsa_query_tile(2, 8)

    def test_unselected_kv_cannot_change_the_output(self):
        """Only the top-k positions may influence a query's answer.

        With ``top_k=1`` each query attends exactly one KV position. Rewriting
        the value at a position no query selected must leave the output bit
        identical; rewriting a selected one must change it. An implementation
        that quietly attends everything passes the oracle test only if the
        oracle is wrong too — this one checks the property directly.
        """
        import torch
        from tnd.models.deepseek import build_dsa_index

        fn, stub, q, k, v, qsl = self._fixture()
        base = fn(stub, q, k, v, qsl, 1, 1)

        idx = build_dsa_index(
            q.transpose(0, 1), k.transpose(0, 1), 1, causal=True,
        )                                        # [H, s, 1]
        selected = set(idx.reshape(-1).tolist())
        unselected = sorted(set(range(self.S)) - selected)
        self.assertTrue(unselected, "fixture must leave a KV position unused")

        v_perturbed = v.clone()
        v_perturbed[unselected[0]] += 100.0
        got = fn(stub, q, k, v_perturbed, qsl, 1, 1)
        self.assertTrue(
            torch.equal(got, base),
            f"position {unselected[0]} is unselected but changed the output",
        )

        v_touched = v.clone()
        v_touched[sorted(selected)[0]] += 100.0
        moved = fn(stub, q, k, v_touched, qsl, 1, 1)
        self.assertFalse(
            torch.equal(moved, base), "a selected position had no effect",
        )

    def test_multiple_prefills_stay_independent(self):
        """Two sequences in one batch each attend only their own KV."""
        import torch

        fn, stub, q, k, v, _ = self._fixture()
        q2 = torch.cat([q, q.flip(0)])
        k2 = torch.cat([k, k.flip(0)])
        v2 = torch.cat([v, v.flip(0)])
        qsl = torch.tensor([0, self.S, 2 * self.S], dtype=torch.int64)

        got = fn(stub, q2, k2, v2, qsl, 2, self.TOP_K)
        first = _reference_dsa(q, k, v, self.TOP_K, self.SM_SCALE)
        second = _reference_dsa(
            q.flip(0), k.flip(0), v.flip(0), self.TOP_K, self.SM_SCALE,
        )
        self.assertLess((got[:self.S] - first).abs().max().item(), 1e-12)
        self.assertLess((got[self.S:] - second).abs().max().item(), 1e-12)

    def test_causal_offset_never_selects_the_future(self):
        """``q_offset`` moves the causal boundary with the tile."""
        import torch
        from tnd.models.deepseek import build_dsa_index

        H, s, D = 2, 8, 4
        torch.manual_seed(11)
        qh = torch.randn(H, s, D)
        kh = torch.randn(H, s, D)
        for offset in range(s):
            idx = build_dsa_index(
                qh[:, offset:offset + 1], kh, s, causal=True, q_offset=offset,
            )                                    # [H, 1, s]
            # topk returns s indices; the legal ones are 0..offset. Positions
            # past the boundary are -inf and may still be returned, but they
            # must never outrank a legal one.
            best = idx[:, 0, 0].tolist()
            self.assertTrue(
                all(b <= offset for b in best),
                f"offset {offset} ranked a future position first: {best}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
