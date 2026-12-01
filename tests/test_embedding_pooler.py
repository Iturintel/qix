"""Unit tests for the Pooler module.

Runs on CPU. Verifies each pooling strategy against a numpy reference,
L2 normalization, and the optional projection layer.

Runs under both stdlib ``unittest`` and ``pytest``:

    python -m unittest tests.test_embedding_pooler -v
    pytest tests/test_embedding_pooler.py -v
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 'python')))

from tnd.embedding.pooler import Pooler


def _hs(num_tokens: int, hidden_size: int) -> torch.Tensor:
    """Deterministic hidden_states: hs[t, h] = t * 0.1 + h * 0.01."""
    t = torch.arange(num_tokens, dtype=torch.float32).unsqueeze(1)
    h = torch.arange(hidden_size, dtype=torch.float32).unsqueeze(0)
    return t * 0.1 + h * 0.01


class TestPooler(unittest.TestCase):

    def test_last_token_no_normalize(self):
        hs = _hs(10, 8)
        starts = torch.tensor([0, 4])
        ends = torch.tensor([4, 10])
        pooler = Pooler("last_token", hidden_size=8, normalize=False,
                        out_dtype=torch.float32)
        out = pooler(hs, starts, ends)
        self.assertEqual(out.shape, (2, 8))
        np.testing.assert_allclose(out.numpy(), hs[[3, 9]].numpy())

    def test_cls_pooling(self):
        hs = _hs(10, 8)
        starts = torch.tensor([0, 4])
        ends = torch.tensor([4, 10])
        pooler = Pooler("cls", hidden_size=8, normalize=False,
                        out_dtype=torch.float32)
        out = pooler(hs, starts, ends)
        np.testing.assert_allclose(out.numpy(), hs[[0, 4]].numpy())

    def test_mean_pooling(self):
        hs = _hs(10, 8)
        starts = torch.tensor([0, 4])
        ends = torch.tensor([4, 10])
        pooler = Pooler("mean", hidden_size=8, normalize=False,
                        out_dtype=torch.float32)
        out = pooler(hs, starts, ends)
        np.testing.assert_allclose(out.numpy(), np.stack([
            hs[0:4].mean(dim=0).numpy(),
            hs[4:10].mean(dim=0).numpy(),
        ]))

    def test_weighted_mean_pooling(self):
        hs = _hs(6, 4)
        starts = torch.tensor([0, 3])
        ends = torch.tensor([3, 6])
        pooler = Pooler("weighted_mean", hidden_size=4, normalize=False,
                        out_dtype=torch.float32)
        out = pooler(hs, starts, ends)
        w0 = torch.tensor([1.0, 2.0, 3.0]) / 6.0
        w1 = torch.tensor([1.0, 2.0, 3.0]) / 6.0
        expected0 = (hs[0:3] * w0.unsqueeze(-1)).sum(dim=0).numpy()
        expected1 = (hs[3:6] * w1.unsqueeze(-1)).sum(dim=0).numpy()
        np.testing.assert_allclose(out.numpy(),
                                   np.stack([expected0, expected1]))

    def test_l2_normalization(self):
        hs = _hs(8, 16)
        starts = torch.tensor([0, 3])
        ends = torch.tensor([3, 8])
        pooler = Pooler("last_token", hidden_size=16, normalize=True,
                        out_dtype=torch.float32)
        out = pooler(hs, starts, ends)
        norms = np.linalg.norm(out.numpy(), axis=1)
        np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-6)

    def test_out_dtype_fp16(self):
        hs = _hs(4, 8)
        starts = torch.tensor([0])
        ends = torch.tensor([4])
        pooler = Pooler("last_token", hidden_size=8, normalize=True,
                        out_dtype=torch.float16)
        out = pooler(hs, starts, ends)
        self.assertEqual(out.dtype, torch.float16)

    def test_empty_input_returns_empty(self):
        hs = _hs(8, 16)
        starts = torch.tensor([], dtype=torch.long)
        ends = torch.tensor([], dtype=torch.long)
        pooler = Pooler("last_token", hidden_size=16, normalize=True,
                        out_dtype=torch.float32)
        out = pooler(hs, starts, ends)
        self.assertEqual(out.shape, (0, 16))

    def test_projection_layer(self):
        hs = _hs(8, 16)
        starts = torch.tensor([0, 4])
        ends = torch.tensor([4, 8])
        proj = nn.Linear(16, 4, bias=False)
        with torch.no_grad():
            proj.weight.fill_(0.0)
            proj.weight[0, 0] = 1.0  # picks first hidden dim only

        pooler = Pooler("last_token", hidden_size=16, normalize=False,
                        projection=proj, embed_dim=4, out_dtype=torch.float32)
        self.assertEqual(pooler.embed_dim, 4)
        out = pooler(hs, starts, ends)
        self.assertEqual(out.shape, (2, 4))
        expected = np.zeros((2, 4), dtype=np.float32)
        expected[0, 0] = hs[3, 0].item()
        expected[1, 0] = hs[7, 0].item()
        np.testing.assert_allclose(out.numpy(), expected)

    def test_projection_changes_embed_dim(self):
        proj = nn.Linear(16, 64, bias=False)
        pooler = Pooler("last_token", hidden_size=16, projection=proj,
                        embed_dim=64)
        self.assertEqual(pooler.embed_dim, 64)

    def test_embed_dim_mismatch_without_projection_raises(self):
        with self.assertRaises(ValueError):
            Pooler("last_token", hidden_size=16, embed_dim=64)

    def test_unknown_strategy_raises(self):
        with self.assertRaises(ValueError):
            Pooler("bogus", hidden_size=16)  # type: ignore[arg-type]


class TestRegistry(unittest.TestCase):

    def test_registry_unknown_model_fails_closed(self):
        from tnd.embedding.registry import resolve_pooling_config
        with self.assertRaises(ValueError):
            resolve_pooling_config("not-a-real-model", None)

    def test_registry_override_wins(self):
        from tnd.config import PoolingConfig
        from tnd.embedding.registry import resolve_pooling_config
        override = PoolingConfig(strategy="mean", normalize=False)
        cfg = resolve_pooling_config("not-a-real-model", override)
        self.assertEqual(cfg.strategy, "mean")
        self.assertFalse(cfg.normalize)

    def test_registry_known_model(self):
        from tnd.embedding.registry import resolve_pooling_config
        cfg = resolve_pooling_config("TinyLlama/TinyLlama-1.1B-Chat-v1.0", None)
        self.assertEqual(cfg.strategy, "last_token")
        self.assertTrue(cfg.normalize)


if __name__ == "__main__":
    unittest.main()
