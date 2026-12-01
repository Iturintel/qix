#!/usr/bin/env python3
"""Tests for model execution profiles, topology resolution, and workload profiles.

These tests verify the Phase 2 pipeline components:

* ``model_profiles.get_profile`` / ``supported_models`` -- static per-model
  execution contracts (weight footprint, known-working GPUs, engine
  restrictions).
* ``topology_resolver.resolve_topologies`` -- prompt-aware GPU candidate
  generation: weights-fit check, KV-cache budgeting, context headroom
  estimation, and engine-support pruning.
* ``topology_resolver.compatible_engines`` -- extracting the viable engine
  list from a topology candidate.
* ``bench_plan_core.get_workload_profile`` -- versioned load-type → workload
  parameter mapping.

No object storage, no network, no GPU provisioning -- all tests are pure dataclass/dict
logic against the hardcoded profile table and VRAM constants.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROVIDERS = REPO / "scripts" / "providers"
sys.path.insert(0, str(PROVIDERS))

from bench_plan_core import get_workload_profile  # noqa: E402
from model_profiles import ModelExecutionProfile, get_profile, supported_models  # noqa: E402
from topology_resolver import TopologyCandidate, compatible_engines, resolve_topologies  # noqa: E402


class TestGLM52FP8Topology(unittest.TestCase):
    """GLM-5.2-FP8 is the primary long-context cell in the coverage matrix."""

    def test_glm52_fp8_20k_chat_returns_candidates(self):
        """20K prompt + chat on GLM-5.2-FP8 must yield b200 and/or b300."""
        profile = get_profile("zai-org/GLM-5.2-FP8")
        topos = resolve_topologies(profile, 20000, "chat", "fp8")
        self.assertGreater(len(topos), 0,
                           "Expected at least one topology for GLM-5.2-FP8 at 20K chat")
        families = {t.gpu_family for t in topos}
        self.assertTrue(
            families & {"b200", "b300"},
            f"Expected b200 or b300 in candidates, got {families}",
        )

    def test_glm52_fp8_candidates_have_correct_gpu_count(self):
        """All candidates must carry min_gpu_count=8 from the profile."""
        profile = get_profile("zai-org/GLM-5.2-FP8")
        topos = resolve_topologies(profile, 20000, "chat", "fp8")
        for t in topos:
            self.assertEqual(t.gpu_count, 8)

    def test_glm52_fp8_sorted_by_kv_budget_descending(self):
        """Candidates must be sorted by kv_cache_budget_gib descending."""
        profile = get_profile("zai-org/GLM-5.2-FP8")
        topos = resolve_topologies(profile, 20000, "chat", "fp8")
        budgets = [t.kv_cache_budget_gib for t in topos]
        self.assertEqual(budgets, sorted(budgets, reverse=True))


class TestDeepSeekV4Pro(unittest.TestCase):
    """DeepSeek-V4-Pro (805 GiB) is b300-only in the coverage matrix."""

    def test_deepseek_v4_pro_only_b300(self):
        """Only b300 should appear -- the profile restricts known_working_gpus."""
        profile = get_profile("deepseek-ai/DeepSeek-V4-Pro")
        topos = resolve_topologies(profile, 20000, "chat", "fp8")
        self.assertGreater(len(topos), 0,
                           "Expected b300 candidate for DeepSeek-V4-Pro")
        for t in topos:
            self.assertEqual(t.gpu_family, "b300",
                             f"DeepSeek-V4-Pro should only yield b300, got {t.gpu_family}")


class TestH100Exclusion(unittest.TestCase):
    """No frontier model should produce h100 candidates (80 GiB too small)."""

    def test_h100_excluded_for_frontier(self):
        """Every frontier model's candidate set must not contain h100."""
        frontier_models = [
            "zai-org/GLM-5.2-FP8",
            "zai-org/GLM-5.1-FP8",
            "nvidia/GLM-5.2-NVFP4",
            "deepseek-ai/DeepSeek-V4-Pro",
            "moonshotai/Kimi-K2.7-Code",
        ]
        for model_id in frontier_models:
            with self.subTest(model=model_id):
                profile = get_profile(model_id)
                topos = resolve_topologies(profile, 20000, "chat", profile.precision)
                families = {t.gpu_family for t in topos}
                self.assertNotIn(
                    "h100", families,
                    f"{model_id} should not yield h100 candidates, got {families}",
                )


class TestNVFP4EngineRestriction(unittest.TestCase):

    def test_nvfp4_prunes_sglang(self):
        """NVFP4 model's topology must mark sglang as unsupported."""
        profile = get_profile("nvidia/GLM-5.2-NVFP4")
        topos = resolve_topologies(profile, 20000, "chat", "nvfp4")
        self.assertGreater(len(topos), 0,
                           "Expected at least one topology for NVFP4 model")
        for t in topos:
            self.assertFalse(
                t.engine_support.get("sglang", True),
                f"sglang should be pruned for NVFP4, got engine_support={t.engine_support}",
            )

    def test_nvfp4_keeps_vllm_and_custom(self):
        """NVFP4 restriction only affects sglang; vllm and custom stay True."""
        profile = get_profile("nvidia/GLM-5.2-NVFP4")
        topos = resolve_topologies(profile, 20000, "chat", "nvfp4")
        for t in topos:
            self.assertTrue(t.engine_support.get("custom", False),
                            "custom (tnd_serve) should always be supported")
            self.assertTrue(t.engine_support.get("vllm", False),
                            "vllm should be supported for NVFP4")


class TestHighPromptSizeFiltering(unittest.TestCase):

    def test_high_prompt_size_filters_low_vram(self):
        """At extreme prompt sizes, low-VRAM candidates are filtered out.

        We compare a moderate prompt (20K chat) against an extreme one
        (500K chat). The extreme case must have fewer or zero candidates,
        and every surviving candidate must have sufficient headroom.
        """
        profile = get_profile("zai-org/GLM-5.2-FP8")

        moderate = resolve_topologies(profile, 20000, "chat", "fp8")
        extreme = resolve_topologies(profile, 500000, "chat", "fp8")

        # Extreme must be a subset (fewer or equal candidates)
        self.assertLessEqual(
            len(extreme), len(moderate),
            "Extreme prompt size should not yield more candidates than moderate",
        )

        # Every surviving candidate must actually support the prompt size
        for t in extreme:
            self.assertGreaterEqual(
                t.estimated_max_context, 500000,
                f"Surviving candidate {t.gpu_family} has insufficient headroom "
                f"({t.estimated_max_context} < 500000)",
            )

    def test_55k_batch_all_survivors_have_headroom(self):
        """At 55K batch, every returned candidate must have adequate headroom."""
        profile = get_profile("zai-org/GLM-5.2-FP8")
        topos = resolve_topologies(profile, 55000, "batch", "fp8")
        for t in topos:
            self.assertGreaterEqual(
                t.estimated_max_context, 55000,
                f"Candidate {t.gpu_family} cannot serve 55K prompt "
                f"(max={t.estimated_max_context})",
            )


class TestMultiNodeModel(unittest.TestCase):

    def test_multi_node_model_no_single_node_candidate(self):
        """GLM-5.2 bf16 needs TP=16; no provider sells 16-GPU nodes."""
        profile = get_profile("zai-org/GLM-5.2")
        self.assertTrue(profile.multi_node,
                        "GLM-5.2 bf16 should be marked multi_node=True")
        topos = resolve_topologies(profile, 20000, "chat", "bf16")
        self.assertEqual(len(topos), 0,
                         "Multi-node model should yield empty candidate list")

    def test_kimi_k3_multi_node_empty(self):
        """Kimi-K3 bf16 also needs TP=16; same expectation."""
        profile = get_profile("moonshotai/Kimi-K3")
        self.assertTrue(profile.multi_node)
        topos = resolve_topologies(profile, 20000, "chat", "bf16")
        self.assertEqual(len(topos), 0)


class TestCompatibleEngines(unittest.TestCase):

    def test_compatible_engines_list(self):
        """compatible_engines returns sorted list of supported engines."""
        profile = get_profile("zai-org/GLM-5.2-FP8")
        topos = resolve_topologies(profile, 20000, "chat", "fp8")
        self.assertGreater(len(topos), 0)
        topo = topos[0]

        engines = compatible_engines(topo, profile)
        self.assertIsInstance(engines, list)
        self.assertIn("custom", engines)
        self.assertIn("vllm", engines)
        self.assertIn("sglang", engines)
        # Should be sorted
        self.assertEqual(engines, sorted(engines))

    def test_compatible_engines_excludes_restricted(self):
        """For NVFP4, compatible_engines must exclude sglang."""
        profile = get_profile("nvidia/GLM-5.2-NVFP4")
        topos = resolve_topologies(profile, 20000, "chat", "nvfp4")
        topo = topos[0]
        engines = compatible_engines(topo, profile)
        self.assertNotIn("sglang", engines)
        self.assertIn("custom", engines)
        self.assertIn("vllm", engines)


class TestWorkloadProfiles(unittest.TestCase):

    def test_get_workload_profile_chat(self):
        """get_workload_profile('chat') returns chat-v1 dict with correct keys."""
        wp = get_workload_profile("chat")
        self.assertIsInstance(wp, dict)
        expected_keys = {
            "output_token_target", "concurrency", "request_count",
            "measurement_duration_s", "streaming", "warmup_requests",
            "prompt_distribution", "arrival",
        }
        self.assertEqual(set(wp.keys()), expected_keys)
        self.assertEqual(wp["concurrency"], 256)
        self.assertTrue(wp["streaming"])
        self.assertEqual(wp["arrival"], "poisson")

    def test_get_workload_profile_batch(self):
        """get_workload_profile('batch') returns batch-v1 dict with correct keys."""
        wp = get_workload_profile("batch")
        self.assertIsInstance(wp, dict)
        expected_keys = {
            "output_token_target", "concurrency", "request_count",
            "measurement_duration_s", "streaming", "warmup_requests",
            "prompt_distribution", "arrival",
        }
        self.assertEqual(set(wp.keys()), expected_keys)
        self.assertEqual(wp["concurrency"], 64)
        self.assertFalse(wp["streaming"])
        self.assertEqual(wp["arrival"], "closed-loop")

    def test_get_workload_profile_invalid(self):
        """get_workload_profile with unknown load_type raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            get_workload_profile("invalid")
        self.assertIn("invalid", str(ctx.exception))


class TestSupportedModels(unittest.TestCase):

    def test_supported_models_nonempty(self):
        """supported_models() returns non-empty list containing GLM-5.2-FP8."""
        models = supported_models()
        self.assertIsInstance(models, list)
        self.assertGreater(len(models), 0)
        self.assertIn("zai-org/GLM-5.2-FP8", models)
        # Must be sorted
        self.assertEqual(models, sorted(models))

    def test_all_profiles_have_required_fields(self):
        """Every profile in PROFILES has all required fields populated."""
        models = supported_models()
        for model_id in models:
            with self.subTest(model=model_id):
                profile = get_profile(model_id)
                self.assertIsInstance(profile, ModelExecutionProfile)
                self.assertTrue(profile.model_id)
                self.assertTrue(profile.architecture)
                self.assertTrue(profile.precision)
                self.assertGreater(profile.min_memory_gib, 0)
                self.assertIsInstance(profile.known_working_gpus, list)
                self.assertGreater(len(profile.known_working_gpus), 0)
                self.assertGreater(profile.min_gpu_count, 0)

    def test_get_profile_unknown_raises_keyerror(self):
        """get_profile with unknown model_id raises KeyError with helpful message."""
        with self.assertRaises(KeyError) as ctx:
            get_profile("nonexistent/model")
        self.assertIn("Supported models", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()