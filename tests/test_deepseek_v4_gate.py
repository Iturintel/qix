"""DeepSeek-V4 registration and capability gate (EPIC-29).

The gate's job is to convert a silent wrong answer into an accurate refusal. It
is checked against the real DeepSeek-V4-Flash config values, not invented ones.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))


class _Cfg:
    """Stand-in for PretrainedConfig — the gate only ever does getattr."""

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _v4_flash_config(**overrides):
    """The published deepseek-ai/DeepSeek-V4-Flash config.json, trimmed to the
    fields the gate reads."""
    cfg = dict(
        architectures=["DeepseekV4ForCausalLM"],
        num_hidden_layers=43,
        hidden_size=4096,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=1024,
        o_groups=8,
        o_lora_rank=1024,
        n_routed_experts=256,
        n_shared_experts=1,
        num_experts_per_tok=6,
        moe_intermediate_size=2048,
        scoring_func="sqrtsoftplus",
        topk_method="noaux_tc",
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        num_hash_layers=3,
        swiglu_limit=10.0,
        sliding_window=128,
        index_topk=512,
        index_n_heads=64,
        index_head_dim=128,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        num_nextn_predict_layers=1,
        compress_ratios=[0, 0] + [4, 128] * 20 + [0],
    )
    cfg.update(overrides)
    return _Cfg(**cfg)


class TestRegistration(unittest.TestCase):
    def test_v4_is_registered_and_advertised_as_servable(self):
        """Registered so the refusal is reachable and informative, and — since
        the 2026-09-09 graduation, where ``__new__`` began constructing a real
        ``V4ForCausalLM`` — advertised as servable. A stale entry in
        ``REFUSING_ARCHITECTURES`` would hide a model TND can run."""
        from tnd.models import (
            REFUSING_ARCHITECTURES,
            REGISTERED_ARCHITECTURES,
            SUPPORTED_ARCHITECTURES,
            get_model_class,
        )
        self.assertIn("DeepseekV4ForCausalLM", REGISTERED_ARCHITECTURES)
        self.assertNotIn("DeepseekV4ForCausalLM", REFUSING_ARCHITECTURES)
        self.assertIn("DeepseekV4ForCausalLM", SUPPORTED_ARCHITECTURES)
        self.assertEqual(
            get_model_class("DeepseekV4ForCausalLM").__name__,
            "TndDeepseekV4ForCausalLM",
        )

    def test_a_servable_architecture_is_still_supported(self):
        # REFUSING_ARCHITECTURES is empty today; SUPPORTED_ARCHITECTURES is
        # still the subtraction, not a hardcoded copy of the registry.
        from tnd.models import SUPPORTED_ARCHITECTURES
        self.assertIn("LlamaForCausalLM", SUPPORTED_ARCHITECTURES)
        self.assertIn("DeepseekV3ForCausalLM", SUPPORTED_ARCHITECTURES)

    def test_v4_does_not_map_to_the_v2_class(self):
        # The whole hazard: V4 is a different attention family, so quietly
        # reusing the MLA model would half-work and serve wrong numbers.
        # Compared at the registry level so the assertion needs no torch.
        from tnd.models import _MODEL_REGISTRY
        self.assertNotEqual(
            _MODEL_REGISTRY["DeepseekV4ForCausalLM"],
            _MODEL_REGISTRY["DeepseekV3ForCausalLM"],
        )
        self.assertEqual(
            _MODEL_REGISTRY["DeepseekV4ForCausalLM"],
            ("tnd.models.deepseek_v4", "TndDeepseekV4ForCausalLM"),
        )


class TestCapabilityGate(unittest.TestCase):
    def _missing(self, cfg):
        from tnd.models.deepseek_v4 import deepseek_v4_missing_capabilities
        return deepseek_v4_missing_capabilities(cfg)

    def test_real_v4_flash_config_names_every_gap(self):
        """The gaps that REMAIN after Phase 2a.

        `o_groups / o_lora_rank`, `num_hash_layers` and `swiglu_limit` were
        implemented on 2026-09-02 (bit-exact against the checkpoint's own
        `inference/model.py`), so reporting them now would send the next reader
        to build something that exists. What is left is the genuinely unbuilt
        part: the KV layout, the indexer, and the residual stream.
        """
        fields = {m.config_field for m in self._missing(_v4_flash_config())}
        for expected in (
            "compress_ratios",
            "sliding_window",
            "index_topk",
            "hc_mult / hc_sinkhorn_iters",
            "num_nextn_predict_layers",
        ):
            self.assertIn(expected, fields)

    def test_phase_2a_capabilities_are_no_longer_reported(self):
        """The other half of the contract: a gate that keeps refusing what has
        shipped is as misleading as one that accepts what has not."""
        fields = {m.config_field for m in self._missing(_v4_flash_config())}
        for gone in ("o_groups / o_lora_rank", "num_hash_layers", "swiglu_limit"):
            self.assertNotIn(gone, fields)

    def test_gap_list_reports_the_per_layer_ratios(self):
        [m] = [m for m in self._missing(_v4_flash_config())
               if m.config_field == "compress_ratios"]
        # 0 = uncompressed, 4 = CSA, 128 = HCA — the three distinct strides
        # that make a uniform KV layout impossible.
        self.assertEqual(m.observed, [0, 4, 128])

    def test_a_field_set_to_zero_is_not_reported(self):
        cfg = _v4_flash_config(num_hash_layers=0, swiglu_limit=0.0)
        fields = {m.config_field for m in self._missing(cfg)}
        self.assertNotIn("num_hash_layers", fields)
        self.assertNotIn("swiglu_limit", fields)

    def test_a_config_asking_for_nothing_new_still_needs_compress_ratios(self):
        """`compress_ratios` is MANDATORY, so a bare config never passes clean.

        It used to: the gate read an absent field as "not requested" and let the
        config through. But that field is what makes a layer CSA, HCA or
        uncompressed, and `DeepseekV4Config` drops it from the constructed
        object -- so absent means unbuildable, not unremarkable.
        """
        missing = self._missing(_Cfg(architectures=["X"]))
        self.assertEqual(["compress_ratios"], [m.config_field for m in missing])
        self.assertIn("ABSENT", missing[0].needs)

    def test_compress_ratios_is_reported_but_never_blocks_construction(self):
        """It is SOFT, and deliberately so.

        `DeepseekV4Config` drops `compress_ratios` when it constructs itself, so
        the gate sees it absent on every real checkpoint and `v4_field()` reads
        it back from config.json at build time. A hard refusal here would refuse
        every genuine V4. What the entry still reports is that greedy parity is
        unconfirmed.
        """
        from tnd.models.deepseek_v4 import _SOFT_FIELDS
        self.assertIn("compress_ratios", _SOFT_FIELDS)
        missing = self._missing(_Cfg(architectures=["X"],
                                     compress_ratios=[0, 4, 128, 0]))
        self.assertEqual(["compress_ratios"], [m.config_field for m in missing])
        self.assertIn("parity", missing[0].needs)

    def test_the_gate_does_not_claim_the_stack_or_loader_are_missing(self):
        """They landed. An error message that says otherwise sends the reader
        to write code that already exists."""
        missing = self._missing(_Cfg(architectures=["X"],
                                     compress_ratios=[0, 4, 128, 0]))
        needs = missing[0].needs
        self.assertNotIn("no loader maps", needs)
        self.assertNotIn("Missing is the stack", needs)

    def test_construction_states_the_evidence_and_the_remaining_approximations(self):
        """WHAT CHANGED, twice. This test first asserted a list of unimplemented
        capabilities; then (2026-09-04) an opt-in refusal because the output was
        unverified. On 2026-09-09 the output WAS verified against DeepSeek's
        reference (parity at 512 and 8,192 tokens, GSM8K-200 98.5%), so the gate
        no longer refuses -- it states the evidence and names what still differs.
        A gate that kept refusing after the measurement would be as misleading
        as one that never refused."""
        import inspect
        from tnd.models import deepseek_v4 as g
        self.assertIn("forced decoding 31/31", g.VERIFICATION)
        self.assertIn("GSM8K", g.VERIFICATION)
        names = [n for n, _ in g.UNVERIFIED_APPROXIMATIONS]
        self.assertIn("num_nextn_predict_layers", names)
        self.assertIn("fp8 activation rounding", names)
        self.assertIn("indexer score precision", names)
        self.assertNotIn("greedy parity", names, "parity is measured, not owed")
        # The env var is accepted for compatibility and consulted by nothing.
        self.assertNotIn("environ", inspect.getsource(g.TndDeepseekV4ForCausalLM))

    def test_a_config_without_compress_ratios_cannot_construct(self):
        # Nothing about the gate resolution makes a ratio-less V4 buildable:
        # without `compress_ratios` there is no CSA/HCA structure to build.
        from tnd.models.deepseek_v4 import TndDeepseekV4ForCausalLM
        with self.assertRaises(ValueError) as ctx:
            TndDeepseekV4ForCausalLM(_Cfg(architectures=["DeepseekV4ForCausalLM"]))
        self.assertIn("compress_ratios", str(ctx.exception))

if __name__ == "__main__":
    unittest.main()
