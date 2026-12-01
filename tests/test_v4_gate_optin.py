"""The V4 gate: refuses genuine gaps outright; builds, and says what was measured.

This module began as a hard refusal, and the reason held: a wrong V4 produces
FLUENT TEXT, not an exception. Then it became an opt-in (TND_V4_UNVERIFIED=1)
so the verification could be run at all. On 2026-09-09 the verification WAS
run -- layer-wise parity against DeepSeek's reference at 512 and 8,192 tokens,
GSM8K-200 at 98.5% -- and the gate now has two tiers:

  HARD   a capability the config asks for that genuinely does not exist. Raises.
  BUILT  everything else. Logs the measured evidence and the approximations that
         remain, by name. TND_V4_UNVERIFIED is accepted and ignored.
"""
from __future__ import annotations

import json
import os
import sys
import types
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.models.deepseek_v4 import (  # noqa: E402
    UNVERIFIED_APPROXIMATIONS,
    TndDeepseekV4ForCausalLM,
    build_v4_stack,
    deepseek_v4_missing_capabilities,
)

# The real V4-Flash fields that drive the gate, with the widths shrunk so these
# are construction tests rather than a 150 GiB allocation.
BASE = dict(
    architectures=["DeepseekV4ForCausalLM"],
    compress_ratios=[0, 0] + [4, 128] * 20 + [4] + [0],
    num_hidden_layers=4, hidden_size=64, num_attention_heads=4, head_dim=32,
    qk_rope_head_dim=8, q_lora_rank=32, o_lora_rank=8, o_groups=2,
    sliding_window=8, vocab_size=64, rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=8,
    n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
    num_hash_layers=3, n_shared_experts=1, scoring_func="sqrtsoftplus",
    routed_scaling_factor=1.5, swiglu_limit=10.0, hc_mult=4,
    hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
    num_nextn_predict_layers=1,
)


def cfg(**kw):
    d = dict(BASE); d.update(kw)
    return types.SimpleNamespace(**d)


class _NoOptIn:
    def __enter__(self):
        self.old = os.environ.pop("TND_V4_UNVERIFIED", None)
        return self

    def __exit__(self, *a):
        if self.old is not None:
            os.environ["TND_V4_UNVERIFIED"] = self.old
        return False


class _OptIn:
    def __enter__(self):
        self.old = os.environ.get("TND_V4_UNVERIFIED")
        os.environ["TND_V4_UNVERIFIED"] = "1"
        return self

    def __exit__(self, *a):
        os.environ.pop("TND_V4_UNVERIFIED", None)
        if self.old is not None:
            os.environ["TND_V4_UNVERIFIED"] = self.old
        return False


class OptInTest(unittest.TestCase):

    def test_without_the_opt_in_it_builds(self):
        with _NoOptIn():
            m = TndDeepseekV4ForCausalLM(cfg(), max_seq_len=256)
        self.assertEqual("V4ForCausalLM", type(m).__name__)

    def test_the_build_log_states_the_evidence_and_every_approximation(self):
        with _NoOptIn(), self.assertLogs("tnd.models.deepseek_v4", "INFO") as cm:
            TndDeepseekV4ForCausalLM(cfg(), max_seq_len=256)
        text = "".join(cm.output)
        self.assertIn("Verified against DeepSeek's reference", text)
        self.assertIn("forced decoding 31/31", text)
        for name, _ in UNVERIFIED_APPROXIMATIONS:
            self.assertIn(name, text)

    def test_with_the_opt_in_it_builds_and_runs(self):
        """The gate returns the ModelRunner ADAPTER, so its forward takes a flat
        batch -- that is the whole point of the adapter existing."""
        with _OptIn():
            m = TndDeepseekV4ForCausalLM(cfg(), max_seq_len=256)
        self.assertEqual("V4ForCausalLM", type(m).__name__)
        out = m(torch.randint(0, 64, (8,)), torch.arange(8),
                block_table=torch.tensor([[3]]),
                query_start_loc=torch.tensor([0, 8]), num_prefills=1)
        self.assertEqual((8, 64), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())

    def test_the_built_model_can_generate(self):
        """`generate` lives on the underlying stack, reachable as `.stack`."""
        with _OptIn():
            m = TndDeepseekV4ForCausalLM(cfg(), max_seq_len=256)
        gen = m.stack.generate(torch.randint(0, 64, (1, 6)), max_new_tokens=4)
        self.assertEqual((1, 4), tuple(gen.shape))

    def test_the_opt_in_is_accepted_and_changes_nothing(self):
        with _OptIn(), self.assertLogs("tnd.models.deepseek_v4", "INFO") as cm:
            m = TndDeepseekV4ForCausalLM(cfg(), max_seq_len=256)
        self.assertEqual("V4ForCausalLM", type(m).__name__)
        self.assertNotIn("UNVERIFIED", "".join(cm.output),
                         "the model is verified; the log must not say otherwise")

    def test_experts_are_packed_by_default(self):
        """Otherwise a real 43-layer build needs 554 GiB and fits nothing."""
        with _OptIn():
            m = TndDeepseekV4ForCausalLM(cfg(), max_seq_len=256)
        # Packed AND stacked by default: the experts live in one buffer per
        # layer (`w13_packed` / `w2_packed`), which is what lets a grouped kernel
        # serve all six selected experts in one launch.
        # Packed AND stacked by default (v83, 2026-09-09): the experts live in
        # one buffer per layer, which is what lets a grouped kernel serve all
        # six selected experts in one launch and what makes the decode step
        # CUDA-graph capturable. TND_V4_STACKED_EXPERTS=0 is the per-expert A/B.
        keys = list(m.stack.state_dict())
        self.assertTrue(any(k.endswith(".experts_stacked.w13_packed") for k in keys), keys[:5])
        self.assertTrue(any(k.endswith(".experts_stacked.w2_scale") for k in keys))
        self.assertTrue(m.stack.blocks[0].ffn.stacked,
                        "grouped MoE is the measured default (v83)")
        with _OptIn(), unittest.mock.patch.dict(os.environ, {"TND_V4_STACKED_EXPERTS": "0"}):
            per_expert = TndDeepseekV4ForCausalLM(cfg(), max_seq_len=256)
        self.assertFalse(per_expert.stack.blocks[0].ffn.stacked,
                         "TND_V4_STACKED_EXPERTS=0 must still give the per-expert loop")
        keys = list(per_expert.stack.state_dict())
        self.assertTrue(any(k.endswith(".w1.packed") for k in keys), keys[:5])
        self.assertTrue(any(k.endswith(".w2.scale") for k in keys))


class HardGapsStillRefuseTest(unittest.TestCase):
    """A genuinely absent capability must raise regardless of the opt-in."""

    def test_an_unknown_scoring_func_is_not_softened(self):
        """Falling through to softmax is what the gate exists to prevent, and it
        must still raise at the MoE even once the model builds."""
        with _OptIn():
            m = TndDeepseekV4ForCausalLM(cfg(scoring_func="mystery"),
                                         max_seq_len=256)
            with self.assertRaises(ValueError):
                m(torch.randint(0, 64, (4,)), torch.arange(4),
                  block_table=torch.tensor([[3]]),
                  query_start_loc=torch.tensor([0, 4]), num_prefills=1)

    def test_the_capability_report_still_enumerates_soft_fields(self):
        """They stay in the report: each carries an approximation, and the
        report is how an operator learns that."""
        got = {m.config_field for m in deepseek_v4_missing_capabilities(cfg())}
        self.assertIn("index_topk", got)
        self.assertIn("num_nextn_predict_layers", got)

    def test_build_v4_stack_is_callable_directly(self):
        """The builder is separate from the gate so tests and tools can
        construct without asserting anything about verification."""
        m = build_v4_stack(cfg(), max_seq_len=256)
        self.assertEqual(4, m.num_layers)


if __name__ == "__main__":
    unittest.main(verbosity=2)
