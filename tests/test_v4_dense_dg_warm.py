"""The load-time DeepGEMM warm-up of V4's dense FP8 layers.

DeepGEMM compiles a kernel config the first time a process meets it, and picks the config
from the row count. On one B200 a config of the joint ``wq_a | wkv`` GEMM met first inside a
served prompt step held every stream for 2.2 s, once per server start.
`V4ForCausalLM._warm_dense_dg` now runs every shape at every row count at load. These tests
pin, on CPU:

1. which layers it warms: one per distinct ``[N, K]``, the joint layers included (they are
   not submodules, so a walk over ``modules()`` alone missed the shape that stalled), and
   none whose route can never be DeepGEMM;
2. the switch and the host without CUDA: nothing is built and nothing runs.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402


def _lin(k, n, gemm="auto", block=128):
    m = Fp8BlockLinear(k, n)
    m.gemm, m.block = gemm, block
    return m


class _Attn:
    """Duck-typed `V4Attention`: wq_a and wkv join into one layer on the first build."""

    def __init__(self, k, nq, nkv):
        self.wq_a, self.wkv = _lin(k, nq), _lin(k, nkv)
        self.builds = 0

    def _in_proj(self):
        self.builds += 1
        return (_lin(self.wq_a.in_features, self.wq_a.out_features + self.wkv.out_features), None)


class _Mlp:
    def __init__(self, k, n):
        self.w1, self.w3 = _lin(k, n), _lin(k, n)

    def _w13(self):
        return _lin(self.w1.in_features, 2 * self.w1.out_features)


class DenseDgLayersTest(unittest.TestCase):
    def test_one_layer_per_shape_joint_layers_included(self):
        a1, a2 = _Attn(256, 128, 64), _Attn(256, 128, 64)
        mlp = _Mlp(256, 128)
        mods = [a1, a1.wq_a, a1.wkv, a2, a2.wq_a, a2.wkv, mlp, mlp.w1, mlp.w3,
                _lin(128, 256), _lin(128, 256),            # the same shape twice
                _lin(512, 384, gemm="mx"),                  # never DeepGEMM
                _lin(512, 640, block=64)]                   # a block DeepGEMM does not take
        got = V4ForCausalLM.dense_dg_layers(mods, cuda_only=False)
        shapes = [tuple(m.weight.shape) for m in got]
        self.assertEqual(len(shapes), len(set(shapes)))
        self.assertEqual(set(shapes), {(128, 256), (64, 256), (192, 256), (256, 256), (256, 128)})
        self.assertIn((192, 256), shapes)                   # wq_a | wkv: the shape that stalled
        self.assertIn((256, 256), shapes)                   # w1 | w3
        self.assertEqual(a1.builds, 1)
        self.assertEqual(V4ForCausalLM.dense_dg_layers(mods), [])   # CPU weights: none on CUDA

    def test_the_switch_and_no_cuda_do_nothing(self):
        def boom(*a, **k):
            raise AssertionError("must not build or warm")
        fake = types.SimpleNamespace(dense_dg_layers=boom, modules=boom, _warm_rows=boom)
        with mock.patch.dict(os.environ, {"TND_V4_DENSE_DG_WARM": "0"}):
            V4ForCausalLM._warm_dense_dg(fake)
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            V4ForCausalLM._warm_dense_dg(fake)


if __name__ == "__main__":
    unittest.main()
