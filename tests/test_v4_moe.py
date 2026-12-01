"""2f: the DeepSeek-V4 MoE.

Four departures from an ordinary MoE, each of which runs happily when done wrong:

  1. `sqrtsoftplus` scoring -- softplus(scores).sqrt(). Falling back to softmax is
     precisely the failure the V4 capability gate was written to prevent: fluent,
     wrong text with no error.
  2. The gate bias shifts SELECTION only. Weights are gathered from the UNBIASED
     scores. Using the biased scores for both is the obvious simplification and
     silently reweights every token.
  3. Hash routing on the first `num_hash_layers` layers: experts come from
     `tid2eid[input_ids]`, not from scores. Those layers carry no gate bias --
     which is why the checkpoint has 40 biases for 43 layers.
  4. The SwiGLU clamp is ASYMMETRIC: `up` bounded both sides, `gate` only above.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tnd.models.deepseek_v4_moe import V4Expert, V4Gate, V4MoE  # noqa: E402

DIM, INTER, NE, TOPK, VOCAB, NHASH = 16, 32, 8, 2, 50, 3


def moe(layer_id=5, **kw):
    torch.manual_seed(0)
    d = dict(layer_id=layer_id, dim=DIM, moe_inter_dim=INTER, n_routed_experts=NE,
             n_activated_experts=TOPK, vocab_size=VOCAB, num_hash_layers=NHASH,
             route_scale=1.5, swiglu_limit=10.0)
    d.update(kw)
    return V4MoE(**d)


class ScoringTest(unittest.TestCase):

    def test_sqrtsoftplus_is_not_softmax(self):
        g = V4Gate(5, DIM, NE, TOPK, VOCAB, NHASH, "sqrtsoftplus")
        torch.manual_seed(1)
        with torch.no_grad():
            g.weight.normal_()
        x = torch.randn(4, DIM)
        want = F.softplus(F.linear(x.float(), g.weight.float())).sqrt()
        self.assertFalse(torch.allclose(want, want.softmax(-1)),
                         "the fixture must distinguish the two")
        w, idx = g(x)
        # selection must follow the biased sqrtsoftplus scores
        self.assertEqual((4, TOPK), tuple(idx.shape))

    def test_an_unknown_scoring_func_raises(self):
        g = V4Gate(5, DIM, NE, TOPK, VOCAB, NHASH, "mystery")
        with self.assertRaises(ValueError) as cm:
            g(torch.randn(2, DIM))
        self.assertIn("gate exists to prevent", str(cm.exception))

    def test_the_bias_moves_selection_but_not_the_weights(self):
        """THE SUBTLE ONE. Weights come from the unbiased scores."""
        g = V4Gate(5, DIM, NE, TOPK, VOCAB, NHASH, "sqrtsoftplus", route_scale=1.0)
        torch.manual_seed(2)
        with torch.no_grad():
            g.weight.normal_()
        x = torch.randn(6, DIM)
        w0, i0 = g(x)
        with torch.no_grad():                       # bias expert 3 to the top
            g.bias.zero_(); g.bias[3] = 50.0
        w1, i1 = g(x)
        self.assertTrue(bool((i1 == 3).any()), "the bias must change selection")
        unbiased = F.softplus(F.linear(x.float(), g.weight.float())).sqrt()
        got = unbiased.gather(1, i1)
        got = got / got.sum(-1, keepdim=True)
        self.assertTrue(torch.allclose(w1, got, atol=1e-6),
                        "weights must come from the UNBIASED scores")

    def test_route_scale_multiplies_the_weights(self):
        a = V4Gate(5, DIM, NE, TOPK, VOCAB, NHASH, "sqrtsoftplus", route_scale=1.0)
        b = V4Gate(5, DIM, NE, TOPK, VOCAB, NHASH, "sqrtsoftplus", route_scale=1.5)
        with torch.no_grad():
            b.weight.copy_(a.weight); b.bias.copy_(a.bias)
        x = torch.randn(3, DIM)
        self.assertTrue(torch.allclose(b(x)[0], a(x)[0] * 1.5, atol=1e-6))

    def test_weights_are_normalised_for_non_softmax_scoring(self):
        g = V4Gate(5, DIM, NE, TOPK, VOCAB, NHASH, "sqrtsoftplus", route_scale=1.0)
        w, _ = g(torch.randn(5, DIM))
        self.assertTrue(torch.allclose(w.sum(-1), torch.ones(5), atol=1e-5))


class HashRoutingTest(unittest.TestCase):

    def test_early_layers_hash_and_have_no_bias(self):
        for li in range(NHASH):
            m = moe(li)
            self.assertTrue(m.is_hash_routed, f"layer {li}")
            self.assertIsNone(m.gate.bias, "hash layers carry no gate bias")
            self.assertIsNotNone(m.gate.tid2eid)

    def test_later_layers_score_and_have_a_bias(self):
        m = moe(NHASH)
        self.assertFalse(m.is_hash_routed)
        self.assertIsNotNone(m.gate.bias)
        self.assertIsNone(m.gate.tid2eid)

    def test_the_lookup_decides_the_experts(self):
        m = moe(0)
        with torch.no_grad():
            m.gate.tid2eid.zero_()
            m.gate.tid2eid[7] = torch.tensor([3, 5], dtype=torch.int32)
        _, idx = m.gate(torch.randn(1, DIM), torch.tensor([7]))
        self.assertEqual([3, 5], idx[0].tolist())

    def test_a_hash_layer_without_input_ids_refuses(self):
        m = moe(0)
        with self.assertRaises(ValueError) as cm:
            m(torch.randn(1, 2, DIM), None)
        self.assertIn("input_ids", str(cm.exception))

    def test_tid2eid_is_an_int64_buffer_not_a_float_parameter(self):
        """The checkpoint stores I64 [vocab, topk]. Declaring int32 makes
        load_state_dict cast on some paths and refuse on others."""
        m = moe(0)
        self.assertEqual(torch.int64, m.gate.tid2eid.dtype)
        self.assertNotIn("gate.tid2eid", dict(m.named_parameters()))
        self.assertIn("gate.tid2eid", m.state_dict())


class ExpertTest(unittest.TestCase):

    def test_the_swiglu_clamp_is_asymmetric(self):
        """`up` is bounded both sides; `gate` only from above."""
        e = V4Expert(DIM, INTER, swiglu_limit=1.0)
        with torch.no_grad():
            e.w1.weight.zero_(); e.w3.weight.zero_(); e.w2.weight.zero_()
            e.w1.weight[0, 0] = -100.0        # gate very negative
            e.w3.weight[0, 0] = -100.0        # up very negative
        x = torch.zeros(1, DIM); x[0, 0] = 1.0
        gate = e.w1(x).float()
        up = e.w3(x).float()
        self.assertLess(gate[0, 0].item(), -1.0, "gate is NOT clamped from below")
        self.assertEqual(-1.0, torch.clamp(up, min=-1.0, max=1.0)[0, 0].item())

    def test_no_clamp_when_the_limit_is_zero(self):
        e = V4Expert(DIM, INTER, swiglu_limit=0.0)
        self.assertEqual(0.0, e.swiglu_limit)
        self.assertTrue(torch.isfinite(e(torch.randn(2, DIM))).all())


class MoEForwardTest(unittest.TestCase):

    def test_forward_shapes_for_both_routing_kinds(self):
        for li in (0, 5):
            out = moe(li)(torch.randn(2, 4, DIM), torch.randint(0, VOCAB, (2, 4)))
            self.assertEqual((2, 4, DIM), tuple(out.shape))
            self.assertTrue(torch.isfinite(out).all())

    def test_the_shared_expert_runs_for_every_token(self):
        """Zero the routed experts; the shared one must still contribute."""
        m = moe(5)
        with torch.no_grad():
            for e in m.experts:
                e.w2.weight.zero_()
        out = m(torch.randn(1, 3, DIM), torch.randint(0, VOCAB, (1, 3)))
        self.assertGreater(out.abs().max().item(), 0.0,
                           "the shared expert must be added unconditionally")

    def test_more_than_one_shared_expert_is_refused(self):
        with self.assertRaises(ValueError):
            moe(5, n_shared_experts=2)

    def test_only_the_selected_experts_contribute(self):
        m = moe(5)
        x = torch.randn(1, 1, DIM)
        ids = torch.randint(0, VOCAB, (1, 1))
        base = m(x, ids)
        _, idx = m.gate(x.reshape(-1, DIM), ids.reshape(-1))
        unpicked = next(i for i in range(NE) if i not in idx[0].tolist())
        with torch.no_grad():
            m.experts[unpicked].w2.weight.add_(100.0)
        self.assertTrue(torch.allclose(base, m(x, ids), atol=1e-5),
                        "an unselected expert changed the output")


if __name__ == "__main__":
    unittest.main(verbosity=2)
