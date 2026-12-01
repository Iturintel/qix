"""GLM-5.2 (``glm_moe_dsa``) support — CPU-runnable parity + wiring suite.

GLM-5.2 is served by the DeepSeek-V3.2-family path: ``GlmMoeDsaForCausalLM``
is registered onto ``tnd.models.deepseek.TndDeepseekV2ForCausalLM`` (same MLA
and checkpoint naming), with two genuinely new pieces this suite proves:

1. **Router parity** — ``DeepseekMoE._route`` with ``scoring_func="sigmoid"``
   / ``topk_method="noaux_tc"`` (fp32 router GEMM, sigmoid scores, top-k on the
   ``e_score_correction_bias``-corrected scores, weights gathered from the
   ORIGINAL sigmoid scores) exactly matches HF ``GlmMoeDsaTopkRouter``
   (transformers >= 5.12) for ``n_group=1``, where HF's group mask is a no-op:
   identical expert ids AND identical weights, bit for bit.
2. **V2-Lite regression** — the pre-existing ``softmax``/``greedy`` routing is
   untouched: bitwise match against a hand-computed softmax top-k reference,
   and no ``e_score_correction_bias`` parameter appears on the gate.
3. **Fail loud** — ``n_group > 1`` (either scoring func) and unknown
   ``topk_method`` raise ``NotImplementedError`` at construction.
4. **RoPE adapter** — ``_resolve_rope_theta`` reads the transformers-v5
   ``rope_parameters`` container (GLM-5.2 ships theta=8e6 there with no
   top-level ``rope_theta`` attribute), an explicit attribute still wins, and
   the 10000 default is unchanged; the MLA module wires the resolved base into
   its rotary (``rotary.base``).
5. **Registry** — ``GlmMoeDsaForCausalLM`` resolves to
   ``TndDeepseekV2ForCausalLM`` and is listed in the unsupported-arch error.
6. **Loader end-to-end** (tmp dir, no download) — a tiny randomly-initialized
   HF ``GlmMoeDsaForCausalLM`` is saved, fake ``self_attn.indexer.*`` and
   MTP-layer (``model.layers.N`` with N >= ``num_hidden_layers``) tensors are
   injected into the safetensors, and ``load_model(..., device="cpu")``:
   logs the loud DSA-full-attention-fallback warning, logs BOTH deliberate-skip
   counts (indexer + MTP), loads ``e_score_correction_bias`` 1:1, keeps a
   list-valued ``eos_token_id`` intact, and prefills finite logits on CPU.
   (``config.json`` is patched to carry ``scoring_func``/``topk_method``
   explicitly, as the real GLM-5.2 checkpoint does — transformers v5 does not
   serialize those extra ctor kwargs, but reads them back as attributes.)
7. **Version floor** — ``_require_transformers_floor`` accepts >= 5.12 and
   rejects 5.9 / 5.11.9 / 5.12.0.dev0 with a clear RuntimeError.
8. **Full-forward parity vs HF** — same tiny checkpoint, fp32 CPU, with
   ``index_topk`` >= sequence length so HF's eager DSA indexer degenerates to
   full attention (what TND computes): cosine >= 0.9999, small max-abs, and
   argmax match at every position on the final logits.
9. **GPU decode/prefill parity** — GLM-shaped MLA dims (``v_head_dim`` (64) !=
   ``qk_nope_head_dim`` (32), the 256-vs-192 GLM signature, plus the
   ``q_lora_rank`` LoRA q-path) through the same absorbed-MQA harness as
   ``tests/test_deepseek_mla_parity.py``. Only torch-side dims differ from the
   CI-proven configuration (the FlashInfer-facing latent dims stay 128/16).
   Skipped without CUDA / FlashInfer-MLA; validated on CI A100, not CPU hosts.

Skipped automatically when torch is missing, when transformers with
``glm_moe_dsa`` (>= 5.12) is unavailable, or (GPU class only) when there is no
CUDA / FlashInfer-MLA. Imports guarded for a torch-less/transformers-less host.

    python -m unittest tests.test_glm_moe_dsa_parity -v
    pytest tests/test_glm_moe_dsa_parity.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)


def _capabilities_torch() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import tnd.models.deepseek  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


def _capabilities_transformers() -> tuple[bool, str]:
    """torch + any transformers (the version-floor unit test gates itself)."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import packaging.version  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


def _capabilities_hf_glm() -> tuple[bool, str]:
    """torch + transformers >= 5.12 exposing the glm_moe_dsa reference model."""
    try:
        import torch  # noqa: F401
        import transformers
        from packaging.version import Version
        if Version(transformers.__version__) < Version("5.12"):
            return False, (
                f"transformers {transformers.__version__} < 5.12 "
                f"(glm_moe_dsa reference unavailable)"
            )
        from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import (
            GlmMoeDsaConfig,  # noqa: F401
        )
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
            GlmMoeDsaForCausalLM,  # noqa: F401
            GlmMoeDsaTopkRouter,  # noqa: F401
        )
        import tnd.models.deepseek  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


def _capabilities_gpu() -> tuple[bool, str]:
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA"
        from tnd.flashinfer_attention import mla_available
        if not mla_available():
            return False, "flashinfer.mla unavailable"
        from tnd.kv_cache import MLAPagedKVCache  # noqa: F401
        import tnd.models.deepseek  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


_TORCH_OK, _TORCH_SKIP = _capabilities_torch()
_TF_OK, _TF_SKIP = _capabilities_transformers()
_HF_OK, _HF_SKIP = _capabilities_hf_glm()
_GPU_OK, _GPU_SKIP = _capabilities_gpu()


# ----------------------------------------------------------------------
# Shared tiny-config builders (small enough that everything runs in seconds).
# ----------------------------------------------------------------------
def _tiny_glm_config_kwargs() -> dict:
    """Tiny GLM-5.2-shape config: 2 layers, hidden 128, 8 routed experts.

    Dims keep the GLM family shape (LoRA q-path, MLA latent, sigmoid/noaux_tc
    routing) at a fraction of the real sizes. ``index_topk=16`` exceeds any
    test sequence length so HF's eager indexer degenerates to full attention.
    """
    return dict(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=8,
        kv_lora_rank=64,
        q_lora_rank=96,
        qk_rope_head_dim=16,
        v_head_dim=32,
        qk_nope_head_dim=32,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        max_position_embeddings=512,
        index_topk=16,
        rope_parameters={"rope_theta": 8000000.0, "rope_type": "default"},
        eos_token_id=[1, 2],
        scoring_func="sigmoid",
        topk_method="noaux_tc",
    )


def _make_moe_namespace(**overrides) -> types.SimpleNamespace:
    """The subset of a DeepSeek/GLM HF config ``DeepseekMoE`` reads."""
    ns = types.SimpleNamespace(
        hidden_size=64,
        n_routed_experts=6,
        num_experts_per_tok=2,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_shared_experts=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        scoring_func="softmax",
        topk_method="greedy",
        n_group=1,
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def _make_mla_config(**overrides) -> types.SimpleNamespace:
    """The subset of a DeepSeek/GLM HF config ``DeepSeekMLA`` reads."""
    ns = types.SimpleNamespace(
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=128,
        q_lora_rank=96,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        attention_bias=False,
        first_k_dense_replace=0,
        rope_scaling=None,
    )
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


# ----------------------------------------------------------------------
# 1. Router parity vs HF GlmMoeDsaTopkRouter (sigmoid / noaux_tc).
# ----------------------------------------------------------------------
@unittest.skipUnless(_HF_OK, _HF_SKIP)
class TestGlmMoeDsaRouterParity(unittest.TestCase):
    """TND ``DeepseekMoE._route`` == HF ``GlmMoeDsaTopkRouter`` exactly."""

    def test_router_parity_sigmoid_noaux_tc_exact(self):
        import torch
        import torch.nn as nn
        from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import (
            GlmMoeDsaConfig,
        )
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
            GlmMoeDsaTopkRouter,
        )
        from tnd.models.deepseek import DeepseekMoE

        torch.manual_seed(0xC0FFEE)
        cfg = GlmMoeDsaConfig(**_tiny_glm_config_kwargs())
        router = GlmMoeDsaTopkRouter(cfg)
        # Non-degenerate routing: distinct sigmoid scores + correction bias.
        nn.init.normal_(router.weight, std=0.2)
        nn.init.normal_(router.e_score_correction_bias, std=0.1)

        moe = DeepseekMoE(cfg)
        moe.gate.weight.data.copy_(router.weight)
        moe.gate.e_score_correction_bias.data.copy_(
            router.e_score_correction_bias
        )

        x = torch.randn(11, cfg.hidden_size)
        with torch.inference_mode():
            _, hf_w, hf_idx = router(x)
            tnd_w, tnd_idx = moe._route(x)

        self.assertEqual(hf_idx.shape, tnd_idx.shape)
        self.assertTrue(
            torch.equal(hf_idx, tnd_idx),
            f"expert ids differ:\nHF {hf_idx}\nTND {tnd_idx}",
        )
        self.assertTrue(
            torch.equal(hf_w, tnd_w),
            "expert weights differ (max |d| = "
            f"{(hf_w - tnd_w).abs().max().item():.3e})",
        )


# ----------------------------------------------------------------------
# 2 + 3. Routing unit tests (torch-only): V2-Lite regression, fail-loud.
# ----------------------------------------------------------------------
@unittest.skipUnless(_TORCH_OK, _TORCH_SKIP)
class TestDeepseekMoERoutingUnit(unittest.TestCase):

    def test_v2lite_softmax_greedy_matches_hand_reference(self):
        """softmax/greedy routing is bitwise-identical to the obvious
        fp32-softmax -> top-k -> (norm, scale) hand computation."""
        import torch
        from tnd.models.deepseek import DeepseekMoE

        torch.manual_seed(0x5EED)
        cfg = _make_moe_namespace(
            scoring_func="softmax", topk_method="greedy", n_group=1,
            norm_topk_prob=True, routed_scaling_factor=2.5,
        )
        moe = DeepseekMoE(cfg)
        x = torch.randn(9, cfg.hidden_size)

        with torch.inference_mode():
            logits = moe.gate(x)
            scores = logits.softmax(dim=-1, dtype=torch.float32)
            ref_w, ref_idx = torch.topk(scores, cfg.num_experts_per_tok, dim=-1)
            ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-20)
            ref_w = (ref_w * cfg.routed_scaling_factor).to(x.dtype)
            got_w, got_idx = moe._route(x)

        self.assertTrue(torch.equal(ref_idx, got_idx), "expert ids differ")
        self.assertTrue(torch.equal(ref_w, got_w), "expert weights differ")

    def test_v2lite_no_correction_bias_registered(self):
        """The noaux_tc correction bias exists ONLY for sigmoid configs."""
        from tnd.models.deepseek import DeepseekMoE

        moe = DeepseekMoE(_make_moe_namespace(
            scoring_func="softmax", topk_method="greedy",
        ))
        self.assertFalse(hasattr(moe.gate, "e_score_correction_bias"))
        self.assertNotIn(
            "e_score_correction_bias", dict(moe.gate.named_parameters()),
        )
        # …and it IS registered for the sigmoid (GLM-5.2 / V3) variant.
        moe_sig = DeepseekMoE(_make_moe_namespace(
            scoring_func="sigmoid", topk_method="noaux_tc",
        ))
        self.assertIn(
            "e_score_correction_bias", dict(moe_sig.gate.named_parameters()),
        )

    def test_fail_loud_n_group_softmax(self):
        from tnd.models.deepseek import DeepseekMoE
        with self.assertRaises(NotImplementedError):
            DeepseekMoE(_make_moe_namespace(
                scoring_func="softmax", topk_method="greedy", n_group=2,
            ))

    def test_fail_loud_n_group_sigmoid(self):
        from tnd.models.deepseek import DeepseekMoE
        with self.assertRaises(NotImplementedError):
            DeepseekMoE(_make_moe_namespace(
                scoring_func="sigmoid", topk_method="noaux_tc", n_group=2,
            ))

    def test_fail_loud_unknown_topk_method(self):
        from tnd.models.deepseek import DeepseekMoE
        with self.assertRaises(NotImplementedError):
            DeepseekMoE(_make_moe_namespace(
                scoring_func="softmax", topk_method="group_limited_greedy",
                n_group=1,
            ))


# ----------------------------------------------------------------------
# 4. RoPE theta adapter (transformers v5 rope_parameters container).
# ----------------------------------------------------------------------
@unittest.skipUnless(_TORCH_OK, _TORCH_SKIP)
class TestGlmMoeDsaRopeAdapter(unittest.TestCase):

    def test_rope_parameters_dict_resolves(self):
        """GLM-5.2 layout: theta only inside rope_parameters -> 8e6."""
        from tnd.models.deepseek import DeepSeekMLA, _resolve_rope_theta

        cfg = _make_mla_config(
            rope_parameters={"rope_theta": 8000000.0, "rope_type": "default"},
        )
        self.assertEqual(_resolve_rope_theta(cfg), 8000000.0)
        mla = DeepSeekMLA(cfg, 0)
        self.assertEqual(mla.rotary.base, 8000000.0)

    def test_rope_parameters_object_resolves(self):
        """Tolerate an object-style rope_parameters container too."""
        from tnd.models.deepseek import _resolve_rope_theta

        cfg = _make_mla_config(
            rope_parameters=types.SimpleNamespace(rope_theta=12345.0),
        )
        self.assertEqual(_resolve_rope_theta(cfg), 12345.0)

    def test_explicit_rope_theta_attr_wins(self):
        """v4-style top-level attribute takes precedence over the container."""
        from tnd.models.deepseek import DeepSeekMLA, _resolve_rope_theta

        cfg = _make_mla_config(
            rope_theta=500000.0,
            rope_parameters={"rope_theta": 8000000.0, "rope_type": "default"},
        )
        self.assertEqual(_resolve_rope_theta(cfg), 500000.0)
        mla = DeepSeekMLA(cfg, 0)
        self.assertEqual(mla.rotary.base, 500000.0)

    def test_default_10000_when_absent(self):
        """Neither attribute nor container -> unchanged 10000 default."""
        from tnd.models.deepseek import DeepSeekMLA, _resolve_rope_theta

        cfg = _make_mla_config()
        self.assertEqual(_resolve_rope_theta(cfg), 10000.0)
        mla = DeepSeekMLA(cfg, 0)
        self.assertEqual(mla.rotary.base, 10000.0)


# ----------------------------------------------------------------------
# 5. Registry.
# ----------------------------------------------------------------------
@unittest.skipUnless(_TORCH_OK, _TORCH_SKIP)
class TestGlmMoeDsaRegistry(unittest.TestCase):

    def test_glm_moe_dsa_registered(self):
        from tnd.models import get_model_class
        from tnd.models.deepseek import TndDeepseekV2ForCausalLM

        self.assertIs(
            get_model_class("GlmMoeDsaForCausalLM"), TndDeepseekV2ForCausalLM,
        )

    def test_unknown_arch_error_lists_glm_moe_dsa(self):
        from tnd.models import get_model_class

        with self.assertRaises(ValueError) as cm:
            get_model_class("NoSuchArchForCausalLM")
        self.assertIn("GlmMoeDsaForCausalLM", str(cm.exception))
        self.assertIn("GlmForCausalLM", str(cm.exception))


# ----------------------------------------------------------------------
# 7. transformers version floor for glm_moe_dsa (>= 5.12).
# ----------------------------------------------------------------------
@unittest.skipUnless(_TF_OK, _TF_SKIP)
class TestGlmMoeDsaTransformersFloor(unittest.TestCase):

    def test_floor_accepts_5_12_and_newer(self):
        import transformers
        from tnd.model_loader import _require_transformers_floor

        for v in ("5.12", "5.12.0", "5.14.1", "6.0"):
            with mock.patch.object(transformers, "__version__", v):
                _require_transformers_floor("glm_moe_dsa", "5.12")  # no raise

    def test_floor_rejects_older(self):
        import transformers
        from tnd.model_loader import _require_transformers_floor

        for v in ("5.9", "5.11.9", "5.12.0.dev0"):
            with mock.patch.object(transformers, "__version__", v):
                with self.assertRaises(RuntimeError) as cm:
                    _require_transformers_floor("glm_moe_dsa", "5.12")
                self.assertIn("glm_moe_dsa", str(cm.exception))
                self.assertIn(v, str(cm.exception))


# ----------------------------------------------------------------------
# 6 + 8. Loader end-to-end and full-forward parity (tiny HF checkpoint).
# ----------------------------------------------------------------------
@unittest.skipUnless(_HF_OK, _HF_SKIP)
class TestGlmMoeDsaLoaderEndToEnd(unittest.TestCase):
    """Build a tiny random HF GLM-5.2 checkpoint in a tmp dir, then exercise
    ``tnd.model_loader.load_model`` on CPU against it (no download)."""

    NUM_FAKE_INDEXER = 3
    NUM_FAKE_MTP = 2

    @classmethod
    def setUpClass(cls):
        import torch
        import torch.nn as nn
        from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import (
            GlmMoeDsaConfig,
        )
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
            GlmMoeDsaForCausalLM,
        )

        cls.torch = torch
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)

        torch.manual_seed(0x5EED)
        cfg = GlmMoeDsaConfig(**_tiny_glm_config_kwargs())
        cfg._attn_implementation = "eager"  # deterministic CPU reference
        cls.cfg = cfg
        hf_model = GlmMoeDsaForCausalLM(cfg)
        hf_model.eval()
        # Non-degenerate routing: the HF ctor zero-inits the router weight and
        # the correction bias; randomize both so routing (and the 1:1 bias
        # load check) is non-trivial.
        for layer in hf_model.model.layers:
            mlp = layer.mlp
            if hasattr(mlp, "gate"):
                nn.init.normal_(mlp.gate.weight, std=0.2)
                nn.init.normal_(mlp.gate.e_score_correction_bias, std=0.1)
        cls.hf_model = hf_model

        hf_model.save_pretrained(cls.tmp.name)

        # The real GLM-5.2 checkpoint config.json carries these routing keys;
        # transformers v5 does not serialize the extra ctor kwargs but reads
        # them back as attributes, so patch the JSON to match the checkpoint.
        cfg_json_path = os.path.join(cls.tmp.name, "config.json")
        with open(cfg_json_path) as f:
            cfg_json = json.load(f)
        cfg_json["scoring_func"] = "sigmoid"
        cfg_json["topk_method"] = "noaux_tc"
        with open(cfg_json_path, "w") as f:
            json.dump(cfg_json, f, indent=2)

        # Inject fake DSA-indexer and MTP-layer tensors (the loader must skip
        # both families with an explicit logged count). Shapes are arbitrary —
        # the keys are classified before any shape check.
        from safetensors.torch import load_file, save_file

        st_path = os.path.join(cls.tmp.name, "model.safetensors")
        sd = load_file(st_path)
        n_layers = cfg.num_hidden_layers
        sd["model.layers.0.self_attn.indexer.fake_extra_a.weight"] = (
            torch.zeros(4, 4))
        sd["model.layers.1.self_attn.indexer.fake_extra_b.weight"] = (
            torch.zeros(4, 4))
        sd["model.layers.1.self_attn.indexer.fake_extra_c.weight"] = (
            torch.zeros(4, 4))
        sd[f"model.layers.{n_layers}.self_attn.q_proj.weight"] = (
            torch.zeros(8, 8))
        sd[f"model.layers.{n_layers}.mlp.down_proj.weight"] = torch.zeros(8, 8)
        save_file(sd, st_path)
        cls.expected_indexer_skips = sum(1 for k in sd if ".indexer." in k)
        cls.expected_mtp_skips = sum(
            1
            for k in sd
            if k.startswith(f"model.layers.{n_layers}.")
        )
        assert cls.expected_indexer_skips >= cls.NUM_FAKE_INDEXER
        assert cls.expected_mtp_skips == cls.NUM_FAKE_MTP

    def _load(self):
        from tnd.model_loader import load_model

        return load_model(self.tmp.name, dtype="float32", device="cpu")

    def _tnd_prefill(self, model, token_ids):
        """One CPU prefill through the TND model (paged MLA cache, SDPA path)."""
        torch = self.torch
        from tnd.kv_cache import MLAPagedKVCache

        cfg = self.cfg
        T = token_ids.shape[0]
        cache = MLAPagedKVCache(
            num_layers=cfg.num_hidden_layers, num_blocks=4, block_size=16,
            kv_lora_rank=cfg.kv_lora_rank,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            dtype=torch.float32, device="cpu",
        )
        return model(
            token_ids=token_ids,
            positions=torch.arange(T, dtype=torch.long),
            kv_cache=cache,
            slot_mapping=torch.arange(T, dtype=torch.int32),
            block_table=torch.zeros(1, 1, dtype=torch.int32),
            seq_lens=torch.tensor([T], dtype=torch.int32),
            query_start_loc=torch.tensor([0, T], dtype=torch.int32),
            num_decodes=0,
            num_prefills=1,
            max_seq_len=T,
        )

    def _token_ids(self, T=10):
        torch = self.torch
        return torch.randint(
            0, self.cfg.vocab_size, (T,),
            generator=torch.Generator().manual_seed(7),
        )

    def test_loader_dsa_warning_and_skip_counts(self):
        """The load must SAY what it drops: DSA fallback warning + one closing
        count line per deliberately-dropped family (indexer, MTP)."""
        with self.assertLogs("tnd.model_loader", level="WARNING") as cm:
            self._load()
        text = "\n".join(cm.output)
        self.assertIn("DSA sparse-attention indexer", text)
        self.assertIn("attention runs FULL", text)
        self.assertIn(
            f"skipped {self.expected_indexer_skips} DSA-indexer tensors "
            f"(DSA not implemented)",
            text,
        )
        self.assertIn(
            f"skipped {self.expected_mtp_skips} MTP-layer tensors "
            f"(speculative decoding unbuilt)",
            text,
        )

    def test_loaded_model_state(self):
        """Bias loads 1:1, list eos survives, CPU prefill yields finite logits."""
        torch = self.torch
        model, config = self._load()

        self.assertEqual(config.eos_token_id, [1, 2])

        for i in range(self.cfg.num_hidden_layers):
            hf_mlp = self.hf_model.model.layers[i].mlp
            if not hasattr(hf_mlp, "gate"):
                continue
            bias_tnd = model.layers[i].mlp.gate.e_score_correction_bias
            bias_hf = hf_mlp.gate.e_score_correction_bias
            self.assertTrue(
                torch.equal(bias_tnd.detach(), bias_hf.detach()),
                f"layer {i}: e_score_correction_bias not loaded 1:1",
            )
            self.assertTrue(
                torch.equal(
                    model.layers[i].mlp.gate.weight.detach(),
                    hf_mlp.gate.weight.detach(),
                ),
                f"layer {i}: router gate.weight not loaded 1:1",
            )

        logits = self._tnd_prefill(model, self._token_ids())
        self.assertEqual(
            logits.shape, (10, self.cfg.vocab_size),
        )
        self.assertTrue(
            torch.isfinite(logits).all().item(), "non-finite logits",
        )

    def test_full_forward_parity_vs_hf(self):
        """Final-logits parity vs the HF reference on CPU fp32.

        ``index_topk`` (16) >= seq len (10), so HF's eager DSA indexer selects
        every position and degenerates to the full causal attention TND
        computes. Acceptance: cosine >= 0.9999, max-abs < 1e-3, argmax equal
        at every position.
        """
        torch = self.torch
        model, _ = self._load()
        token_ids = self._token_ids()
        got = self._tnd_prefill(model, token_ids).float()

        with torch.inference_mode():
            out = self.hf_model(
                input_ids=token_ids.unsqueeze(0),
                position_ids=torch.arange(
                    token_ids.shape[0], dtype=torch.long).unsqueeze(0),
                use_cache=False,
            )
        ref = out.logits[0].float()

        self.assertEqual(ref.shape, got.shape)
        cos = torch.nn.functional.cosine_similarity(
            ref.reshape(1, -1), got.reshape(1, -1), dim=-1,
        ).item()
        max_abs = (ref - got).abs().max().item()
        self.assertGreaterEqual(cos, 0.9999, f"cosine {cos:.6f} < 0.9999")
        self.assertLess(max_abs, 1e-3, f"max-abs {max_abs:.5f} >= 1e-3")
        self.assertTrue(
            torch.equal(got.argmax(-1), ref.argmax(-1)),
            "argmax mismatch at some position",
        )


# ----------------------------------------------------------------------
# 9. GPU-gated decode/prefill parity with GLM-shaped MLA dims.
#
# Same absorbed-MQA harness as tests/test_deepseek_mla_parity.py (naive
# materialized-MHA oracle vs the TND layer), but with the GLM-5.2 dim
# signature: v_head_dim (64) != qk_nope_head_dim (32) — the real 256-vs-192
# ratio — plus the q_lora_rank LoRA q-path GLM uses. Only torch-side dims
# differ from the CI-proven configuration: the FlashInfer-facing latent dims
# (kv_lora_rank=128, qk_rope_head_dim=16) are unchanged, so the MLA wrapper
# plan shape is the one already validated. Validated on CI A100; always
# skipped on CPU-only hosts.
# ----------------------------------------------------------------------
@unittest.skipUnless(_GPU_OK, _GPU_SKIP)
class TestGlmMoeDsaDecodeParityGPU(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.device = "cuda"
        cls.dtype = torch.float16
        cls.page_size = 16

    def _build_layer(self):
        torch = self.torch
        from tnd.models.deepseek import DeepSeekMLA

        cfg = _make_mla_config(
            v_head_dim=64,      # GLM: v (256) > qk_nope (192) — v != qk_nope
            q_lora_rank=96,     # GLM/V3 LoRA q-path
            rope_theta=8000000.0,  # GLM-5.2 base
        )
        torch.manual_seed(0x5EED)
        layer = DeepSeekMLA(cfg, 0).to(device=self.device, dtype=self.dtype)
        for p in layer.parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.02)
        layer.eval()
        layer.process_weights_after_loading()
        return layer, cfg

    def _make_rope(self, cfg):
        from tnd.rotary_embedding import get_rope
        return get_rope(
            cfg.qk_rope_head_dim, cfg.max_position_embeddings,
            cfg.rope_theta, cfg.rope_scaling,
        ).to(self.device)

    def _make_mla_cache_and_runner(self, cfg):
        from tnd.kv_cache import MLAPagedKVCache
        from tnd.flashinfer_attention import FlashInferMLADecodeRunner
        num_blocks = 64
        cache = MLAPagedKVCache(
            num_layers=1, num_blocks=num_blocks, block_size=self.page_size,
            kv_lora_rank=cfg.kv_lora_rank, qk_rope_head_dim=cfg.qk_rope_head_dim,
            dtype=self.dtype, device=self.device,
        )
        runner = FlashInferMLADecodeRunner(
            max_num_seqs=4, max_blocks_per_seq=num_blocks // 4,
            page_size=self.page_size, num_heads=cfg.num_attention_heads,
            kv_lora_rank=cfg.kv_lora_rank, qk_rope_head_dim=cfg.qk_rope_head_dim,
            dtype=self.dtype, device=self.device,
        )
        cache._mla_runner = runner
        return cache, runner

    # In-test naive oracle: fully materialized causal MHA sharing the TND
    # layer's weights (mirrors tests/test_deepseek_mla_parity.py).
    def _naive_reference(self, layer, hidden_states, positions, rope):
        torch = self.torch
        T = hidden_states.shape[0]
        H, P, R, V, Lkv = (
            layer.num_heads, layer.qk_nope_head_dim, layer.qk_rope_head_dim,
            layer.v_head_dim, layer.kv_lora_rank,
        )
        sm_scale = (P + R) ** -0.5

        c = layer.kv_a_proj_with_mqa(hidden_states)
        kv_c, k_pe = c.split([Lkv, R], dim=-1)
        kv_c_n = layer.kv_a_layernorm(kv_c)
        kvb = layer.kv_b_proj(kv_c_n).view(T, H, P + V)
        k_nope, v = kvb.split([P, V], dim=-1)

        q = layer.q_b_proj(layer.q_a_layernorm(layer.q_a_proj(hidden_states)))
        q = q.view(T, H, P + R)
        q_nope, q_pe = q.split([P, R], dim=-1)

        di = type(layer)._deinterleave_pe
        k_pe_h = di(k_pe).unsqueeze(1)
        q_pe_r, k_pe_r = rope(di(q_pe), k_pe_h, positions)
        k_pe_exp = k_pe_r.expand(T, H, R)

        q_full = torch.cat([q_nope, q_pe_r], dim=-1)
        k_full = torch.cat([k_nope, k_pe_exp], dim=-1)

        import torch.nn.functional as Fn
        o = Fn.scaled_dot_product_attention(
            q_full.transpose(0, 1), k_full.transpose(0, 1),
            v.transpose(0, 1), is_causal=True, scale=sm_scale,
        )
        o = o.transpose(0, 1).reshape(T, H * V)
        return layer.o_proj(o)

    def _assert_parity(self, ref, got, tag):
        torch = self.torch
        ref_f = ref.float().reshape(-1)
        got_f = got.float().reshape(-1)
        self.assertEqual(ref.shape, got.shape, f"{tag}: shape mismatch")
        cos = torch.nn.functional.cosine_similarity(
            ref_f.unsqueeze(0), got_f.unsqueeze(0), dim=-1,
        ).item()
        max_abs = (ref_f - got_f).abs().max().item()
        self.assertGreaterEqual(cos, 0.999, f"{tag}: cosine {cos:.6f} < 0.999")
        self.assertLess(max_abs, 1e-2, f"{tag}: max-abs {max_abs:.5f} >= 1e-2")

    def test_prefill_glm_dims(self):
        torch = self.torch
        layer, cfg = self._build_layer()
        rope = self._make_rope(cfg)
        cache, _ = self._make_mla_cache_and_runner(cfg)

        T = 12
        hidden = torch.randn(
            T, cfg.hidden_size, dtype=self.dtype, device=self.device) * 0.5
        positions = torch.arange(T, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            got = layer(
                hidden_states=hidden,
                positions=positions,
                kv_cache=cache,
                slot_mapping=torch.arange(
                    T, dtype=torch.int32, device=self.device),
                block_table=torch.arange(
                    1, dtype=torch.int32, device=self.device).view(1, -1),
                seq_lens=torch.tensor(
                    [T], dtype=torch.int32, device=self.device),
                query_start_loc=torch.tensor(
                    [0, T], dtype=torch.int32, device=self.device),
                num_decodes=0,
                num_prefills=1,
                max_seq_len=T,
            )
            ref = self._naive_reference(layer, hidden, positions, rope)
        self._assert_parity(ref, got, "GLM-dims prefill (v != qk_nope)")

    def test_decode_glm_dims(self):
        torch = self.torch
        layer, cfg = self._build_layer()
        rope = self._make_rope(cfg)
        cache, runner = self._make_mla_cache_and_runner(cfg)

        prefix_len = 7
        prefix_hidden = torch.randn(
            prefix_len, cfg.hidden_size, dtype=self.dtype,
            device=self.device) * 0.5
        with torch.inference_mode():
            layer(
                hidden_states=prefix_hidden,
                positions=torch.arange(
                    prefix_len, dtype=torch.long, device=self.device),
                kv_cache=cache,
                slot_mapping=torch.arange(
                    prefix_len, dtype=torch.int32, device=self.device),
                block_table=torch.arange(
                    1, dtype=torch.int32, device=self.device).view(1, -1),
                seq_lens=torch.tensor(
                    [prefix_len], dtype=torch.int32, device=self.device),
                query_start_loc=torch.tensor(
                    [0, prefix_len], dtype=torch.int32, device=self.device),
                num_decodes=0,
                num_prefills=1,
                max_seq_len=prefix_len,
            )

        new_hidden = torch.randn(
            1, cfg.hidden_size, dtype=self.dtype, device=self.device) * 0.5
        full_len = prefix_len + 1
        runner.prepare(
            torch.arange(1, dtype=torch.int32, device=self.device).view(1, -1),
            torch.tensor([full_len], dtype=torch.int32, device=self.device),
            scale=layer.sm_scale,
        )
        with torch.inference_mode():
            got = layer(
                hidden_states=new_hidden,
                positions=torch.tensor(
                    [prefix_len], dtype=torch.long, device=self.device),
                kv_cache=cache,
                slot_mapping=torch.tensor(
                    [prefix_len], dtype=torch.int32, device=self.device),
                block_table=torch.arange(
                    1, dtype=torch.int32, device=self.device).view(1, -1),
                seq_lens=torch.tensor(
                    [full_len], dtype=torch.int32, device=self.device),
                query_start_loc=torch.tensor(
                    [0, 1], dtype=torch.int32, device=self.device),
                num_decodes=1,
                num_prefills=0,
                max_seq_len=full_len,
            )
            all_hidden = torch.cat([prefix_hidden, new_hidden], dim=0)
            all_pos = torch.arange(
                full_len, dtype=torch.long, device=self.device)
            ref = self._naive_reference(
                layer, all_hidden, all_pos, rope)[-1:].contiguous()
        runner._plan_valid = False
        self._assert_parity(ref, got, "GLM-dims decode (v != qk_nope)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
