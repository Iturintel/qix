"""FP8 block-quant dequant-on-load — CPU-runnable unit tests.

Covers the ``quantization_config = {quant_method: "fp8", weight_block_size:
[128, 128], modules_to_not_convert: [...]}`` checkpoint layout used by
``zai-org/GLM-5.2-FP8`` (converted Linears stored as ``<name>.weight``
float8_e4m3fn + sibling ``<name>.weight_scale_inv`` fp32, one scale per
128x128 tile):

1. **Reference dequant** — ``_dequant_fp8_block`` matches an independently
   computed block-unpack: bit-exact for power-of-2 scales, within one bf16
   rounding step for amax scales; edge tiles (N, K not multiples of 128) are
   clipped correctly; a wrong scale shape fails loud.
2. **End-to-end roundtrip** — a tiny randomly-initialized HF
   ``GlmMoeDsaForCausalLM`` is quantized per-block to e4m3+scale_inv and
   written as a synthetic FP8 checkpoint (both sharded-with-index and single
   safetensors layouts); ``load_model(..., device="cpu")`` dequantizes before
   the gate_up fusion buffers, so fused params equal the reference dequant of
   the originals. Indexer FP8 tensors (and their scales) and MTP-layer
   tensors are dropped through the existing deliberate-skip path.
3. **modules_to_not_convert** — layernorms/router/embed/lm_head (and a
   deliberately exempted Linear) load as plain bf16, untouched.
4. **Fail loud** — a converted key with no sibling ``weight_scale_inv``
   raises a clear RuntimeError naming the key.
5. **Non-FP8 unaffected** — the same tiny checkpoint without a
   quantization_config loads byte-identically to before.

Skipped automatically when torch or transformers >= 5.12 (glm_moe_dsa) is
unavailable. Imports guarded for a torch-less/transformers-less host.

    python -m unittest tests.test_model_loader_fp8 -v
    pytest tests/test_model_loader_fp8.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)


def _capabilities_torch() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import tnd.model_loader  # noqa: F401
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
        )
        import tnd.model_loader  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


_TORCH_OK, _TORCH_SKIP = _capabilities_torch()
_HF_OK, _HF_SKIP = _capabilities_hf_glm()

_BLOCK = (128, 128)  # the GLM-5.2-FP8 weight_block_size


def _tiny_glm_config_kwargs() -> dict:
    """Same tiny GLM-5.2 shape as tests/test_glm_moe_dsa_parity.py: 2 layers
    (1 dense + 1 MoE), hidden 128, 8 routed experts — small enough that every
    test runs in seconds, with dims that are NOT multiples of 128 so edge
    tiles are exercised (e.g. q_b_proj is [192, 96])."""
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


# ----------------------------------------------------------------------
# Reference quantizer/dequantizer (independent of the loader implementation).
# ----------------------------------------------------------------------
def _block_quantize(w, block=_BLOCK, scale_kind="amax", seed=0):
    """Quantize a 2-D fp32 weight per ``block`` tile to e4m3 + fp32 scale_inv.

    ``scale_kind="pow2"`` draws power-of-2 scales (exactly representable, so
    dequant is bit-exact); ``"amax"`` uses amax/448 like the real quantizer.
    """
    import torch

    n, k = w.shape
    br, bc = block
    rows, cols = (n + br - 1) // br, (k + bc - 1) // bc
    gen = torch.Generator().manual_seed(seed)
    scale = torch.empty(rows, cols, dtype=torch.float32)
    for i in range(rows):
        for j in range(cols):
            if scale_kind == "pow2":
                exponent = int(torch.randint(
                    -3, 3, (1,), generator=gen).item())
                scale[i, j] = 2.0 ** exponent
            else:
                blk = w[i * br:(i + 1) * br, j * bc:(j + 1) * bc]
                scale[i, j] = (blk.abs().max() / 448.0).clamp_min(1e-8)
    expanded = (
        scale.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)[:n, :k]
    )
    q = (w.float() / expanded).to(torch.float8_e4m3fn)
    return q, scale


def _ref_dequant(q, scale, block=_BLOCK):
    """Independent block-unpack reference in float64 with explicit index
    arithmetic: ``w[i, j] = q[i, j] * scale[min(i//Br, R-1), min(j//Bc, C-1)]``."""
    import torch

    n, k = q.shape
    ii = (torch.arange(n) // block[0]).clamp(max=scale.shape[0] - 1)
    jj = (torch.arange(k) // block[1]).clamp(max=scale.shape[1] - 1)
    return q.to(torch.float64) * scale.to(torch.float64)[ii][:, jj]


def _is_convertible_linear(hf_key: str) -> bool:
    """Mirror of the real checkpoint's conversion rule on the tiny model:
    every 2-D Linear weight under self_attn/mlp EXCEPT the MoE router gate,
    embeddings, and lm_head."""
    if not hf_key.endswith(".weight"):
        return False
    if hf_key.startswith(("model.embed_tokens.", "lm_head.")):
        return False
    if "layernorm" in hf_key:  # norms are 1-D and never converted
        return False
    if ".mlp.gate." in hf_key:  # router (gate.weight, e_score_correction_bias)
        return False
    if ".indexer." in hf_key:
        # The real checkpoint converts indexer.wq_b/wk but NOT
        # indexer.weights_proj/k_norm; handled explicitly by the caller.
        return False
    return (".self_attn." in hf_key) or (".mlp." in hf_key)


def _modules_to_not_convert(state_dict) -> list[str]:
    """Module-path entries covering every tensor NOT converted, mirroring the
    real checkpoint's list: strip a trailing ``.weight`` (norms, gates,
    embeddings are modules), keep anything else whole (the real list carries
    full parameter paths like ``....k_norm.bias`` and
    ``....gate.e_score_correction_bias`` verbatim)."""
    entries = set()
    for key in state_dict:
        if _is_convertible_linear(key):
            continue
        entries.add(key[: -len(".weight")] if key.endswith(".weight") else key)
    return sorted(entries)


# ----------------------------------------------------------------------
# 1. Pure dequant unit tests (torch only, no transformers).
# ----------------------------------------------------------------------
@unittest.skipUnless(_TORCH_OK, _TORCH_SKIP)
class TestFp8BlockDequantUnit(unittest.TestCase):

    def test_dequant_pow2_exact_edge_tiles(self):
        """Exact for power-of-2 scales, incl. N/K not multiples of 128."""
        import torch
        from tnd.model_loader import _dequant_fp8_block

        torch.manual_seed(0x5EED)
        for shape in ((128, 128), (192, 96), (130, 257), (64, 128), (256, 64)):
            w = torch.randn(shape, dtype=torch.float32)
            q, s = _block_quantize(w, scale_kind="pow2", seed=hash(shape) % 2**31)
            got = _dequant_fp8_block(q, s, *_BLOCK, torch.float32)
            ref = _ref_dequant(q, s)
            self.assertEqual(got.shape, w.shape)
            self.assertTrue(
                torch.equal(got.double(), ref),
                f"{shape}: pow2 dequant not bit-exact "
                f"(max |d| = {(got.double() - ref).abs().max().item():.3e})",
            )

    def test_dequant_amax_within_bf16_rounding(self):
        """Arbitrary scales: fp32-product-then-round is within one bf16 ulp
        of the float64 reference."""
        import torch
        from tnd.model_loader import _dequant_fp8_block

        torch.manual_seed(0xC0FFEE)
        w = torch.randn(192, 96, dtype=torch.float32) * 3.0
        q, s = _block_quantize(w, scale_kind="amax")
        got = _dequant_fp8_block(q, s, *_BLOCK, torch.bfloat16)
        ref = _ref_dequant(q, s)
        err = (got.double() - ref).abs()
        tol = ref.abs() * 5e-3 + 1e-12  # bf16 eps is 2**-8
        self.assertTrue(
            bool((err <= tol).all()),
            f"bf16 dequant off by {(err / (ref.abs() + 1e-12)).max().item():.3e} rel",
        )

    def test_dequant_scale_shape_mismatch_fails_loud(self):
        import torch
        from tnd.model_loader import _dequant_fp8_block

        q = torch.zeros(192, 96).to(torch.float8_e4m3fn)
        bad = torch.ones(3, 3)
        with self.assertRaises(RuntimeError) as cm:
            _dequant_fp8_block(q, bad, *_BLOCK, torch.float32)
        self.assertIn("scale shape mismatch", str(cm.exception))

    def test_parse_quantization_config(self):
        from tnd.model_loader import _fp8_block_quant_config

        block = _fp8_block_quant_config(types.SimpleNamespace(
            quantization_config={
                "quant_method": "fp8", "fmt": "e4m3",
                "weight_block_size": [128, 128],
                "modules_to_not_convert": ["lm_head"],
            },
        ))
        self.assertIsNotNone(block)
        self.assertEqual((block.block_rows, block.block_cols), (128, 128))
        self.assertEqual(block.modules_to_not_convert, ("lm_head",))

        # Absent / non-fp8 / non-block configs leave the loader untouched.
        self.assertIsNone(_fp8_block_quant_config(types.SimpleNamespace()))
        self.assertIsNone(_fp8_block_quant_config(types.SimpleNamespace(
            quantization_config={"quant_method": "awq"},
        )))
        self.assertIsNone(_fp8_block_quant_config(types.SimpleNamespace(
            quantization_config={"quant_method": "fp8"},  # no block grid
        )))
        with self.assertRaises(RuntimeError):
            _fp8_block_quant_config(types.SimpleNamespace(
                quantization_config={
                    "quant_method": "fp8", "weight_block_size": [128],
                },
            ))
        with self.assertRaises(RuntimeError):
            _fp8_block_quant_config(types.SimpleNamespace(
                quantization_config={
                    "quant_method": "fp8", "fmt": "e4m3x",
                    "weight_block_size": [128, 128],
                },
            ))

    def test_is_converted_prefix_rule(self):
        """``mlp.gate`` covers gate.weight/e_score_correction_bias but must NOT
        cover gate_proj.weight (prefix-with-dot, not substring)."""
        from tnd.model_loader import _Fp8BlockQuant

        block = _Fp8BlockQuant((128, 128), [
            "model.layers.3.mlp.gate",
            "model.layers.3.mlp.gate.e_score_correction_bias",
            "model.layers.0.input_layernorm",
            "lm_head",
        ])
        self.assertFalse(block.is_converted("model.layers.3.mlp.gate.weight"))
        self.assertFalse(
            block.is_converted("model.layers.3.mlp.gate.e_score_correction_bias"))
        self.assertFalse(block.is_converted("model.layers.0.input_layernorm.weight"))
        self.assertFalse(block.is_converted("lm_head.weight"))
        self.assertTrue(block.is_converted("model.layers.3.mlp.gate_proj.weight"))
        self.assertTrue(block.is_converted("model.layers.0.self_attn.q_a_proj.weight"))


# ----------------------------------------------------------------------
# 2-5. End-to-end loader tests on a synthetic tiny FP8 checkpoint.
# ----------------------------------------------------------------------
@unittest.skipUnless(_HF_OK, _HF_SKIP)
class TestFp8LoaderEndToEnd(unittest.TestCase):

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
        torch.manual_seed(0x5EED)
        cfg = GlmMoeDsaConfig(**_tiny_glm_config_kwargs())
        cls.cfg = cfg
        hf_model = GlmMoeDsaForCausalLM(cfg).eval()
        for layer in hf_model.model.layers:
            mlp = layer.mlp
            if hasattr(mlp, "gate"):
                nn.init.normal_(mlp.gate.weight, std=0.2)
                nn.init.normal_(mlp.gate.e_score_correction_bias, std=0.1)
        cls.hf_model = hf_model
        # fp32 reference state dict in the REAL checkpoint's key layout:
        # transformers v5 keeps experts fused in memory
        # (``mlp.experts.gate_up_proj`` [E, ...]) and only re-splits to
        # per-expert ``mlp.experts.N.{gate,up,down}_proj.weight`` on
        # save_pretrained via its checkpoint-conversion mapping — so read the
        # reference back from the saved safetensors, not state_dict().
        from safetensors.torch import load_file

        cls.tmp_src = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp_src.cleanup)
        hf_model.save_pretrained(cls.tmp_src.name)
        cls.orig_sd = load_file(
            os.path.join(cls.tmp_src.name, "model.safetensors"))
        cls.converted = sorted(k for k in cls.orig_sd if _is_convertible_linear(k))
        # Realism: the real checkpoint also converts indexer.wq_b/wk.
        cls.indexer_fp8 = sorted(
            k for k in cls.orig_sd
            if ".indexer." in k and k.endswith(("wq_b.weight", "wk.weight"))
        )
        assert cls.converted, "tiny model has no convertible Linears?"

    # -- checkpoint writers -------------------------------------------------
    def _fp8_tensors(self, scale_kind, extra_mntc=(), drop_scale_for=None,
                     seed=0xF8):
        """Build {name: tensor} for the synthetic FP8 checkpoint plus the
        per-key expectation records. Mirrors the real checkpoint: converted
        Linears as fp8+scale_inv, everything else bf16; indexer.wq_b/wk are
        fp8 too; indexer.weights_proj stays bf16 and is NOT listed in
        modules_to_not_convert (exactly like zai-org/GLM-5.2-FP8)."""
        torch = self.torch
        tensors: dict[str, torch.Tensor] = {}
        deq_ref: dict[str, torch.Tensor] = {}   # hf_key -> fp64 reference
        plain: dict[str, torch.Tensor] = {}     # hf_key -> bf16 stored value
        mntc = set(_modules_to_not_convert(self.orig_sd)) | set(extra_mntc)

        def covered(key: str) -> bool:
            return any(key == m or key.startswith(m + ".") for m in mntc)

        for i, (key, w) in enumerate(sorted(self.orig_sd.items())):
            convert = (
                w.dim() == 2
                and (key in self.converted or key in self.indexer_fp8)
                and not covered(key)
            )
            if convert:
                q, s = _block_quantize(w, scale_kind=scale_kind, seed=seed + i)
                tensors[key] = q
                if key != drop_scale_for:
                    tensors[key + "_scale_inv"] = s
                deq_ref[key] = _ref_dequant(q, s)
            else:
                tensors[key] = w.to(torch.bfloat16)
                plain[key] = tensors[key]

        # Fake MTP-layer tensors (layer idx >= num_hidden_layers): one fp8
        # with scale, one bf16 — both must drop via the deliberate-skip path.
        n_layers = self.cfg.num_hidden_layers
        mtp_w = torch.randn(32, 32)
        q, s = _block_quantize(mtp_w, scale_kind="pow2", seed=seed + 999)
        tensors[f"model.layers.{n_layers}.mlp.down_proj.weight"] = q
        tensors[f"model.layers.{n_layers}.mlp.down_proj.weight_scale_inv"] = s
        tensors[f"model.layers.{n_layers}.input_layernorm.weight"] = (
            torch.randn(32).to(torch.bfloat16))

        return tensors, deq_ref, plain, sorted(mntc)

    def _write_checkpoint(self, directory, tensors, mntc, sharded):
        from safetensors.torch import save_file

        self.cfg.save_pretrained(directory)
        cfg_json_path = os.path.join(directory, "config.json")
        with open(cfg_json_path) as f:
            cfg_json = json.load(f)
        # transformers v5 does not serialize these ctor kwargs; the real
        # GLM-5.2 checkpoint carries them in config.json. ``architectures``
        # is a model-level field that config.save_pretrained omits.
        cfg_json["architectures"] = ["GlmMoeDsaForCausalLM"]
        cfg_json["scoring_func"] = "sigmoid"
        cfg_json["topk_method"] = "noaux_tc"
        cfg_json["quantization_config"] = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": mntc,
        }
        with open(cfg_json_path, "w") as f:
            json.dump(cfg_json, f, indent=2)

        if not sharded:
            save_file(tensors, os.path.join(directory, "model.safetensors"))
            return

        # Two shards: expert tensors in shard 2, everything else in shard 1
        # (each weight stays colocated with its scale, like the real index).
        groups = {"model-00001-of-00002.safetensors": {},
                  "model-00002-of-00002.safetensors": {}}
        weight_map = {}
        for key, tensor in tensors.items():
            shard = ("model-00002-of-00002.safetensors"
                     if ".experts." in key
                     else "model-00001-of-00002.safetensors")
            groups[shard][key] = tensor
            weight_map[key] = shard
        total = 0
        for shard, group in groups.items():
            total += sum(t.numel() * t.element_size() for t in group.values())
            save_file(group, os.path.join(directory, shard))
        with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": total},
                       "weight_map": weight_map}, f)

    def _load(self, directory, dtype):
        from tnd.model_loader import load_model

        return load_model(directory, dtype=dtype, device="cpu")

    def _assert_param(self, model, tnd_key, expected_fp64, exact):
        torch = self.torch
        parts = tnd_key.split(".")
        module = model
        for part in parts[:-1]:
            module = module[int(part)] if part.isdigit() else getattr(module, part)
        got = getattr(module, parts[-1]).detach()
        if exact:
            self.assertTrue(
                torch.equal(got.double(), expected_fp64),
                f"{tnd_key}: not bit-exact "
                f"(max |d| = {(got.double() - expected_fp64).abs().max().item():.3e})",
            )
        else:
            err = (got.double() - expected_fp64).abs()
            tol = expected_fp64.abs() * 5e-3 + 1e-12
            self.assertTrue(
                bool((err <= tol).all()),
                f"{tnd_key}: exceeds bf16 rounding "
                f"(max rel {(err / (expected_fp64.abs() + 1e-12)).max().item():.3e})",
            )

    def _fused(self, ref, gate_key, up_key):
        return self.torch.cat([ref(gate_key), ref(up_key)], dim=0)

    def _check_roundtrip(self, model, deq_ref, plain, exact):
        """Dequant-before-fusion: fused and plain params equal the reference
        dequant of the originals; exempted tensors are the bf16 originals."""

        def d(key):
            return deq_ref[key]

        def p(key):
            return plain[key].double()

        # Fused dense MLP (layer 0) and fused expert/shared MLP (layer 1).
        self._assert_param(model, "layers.0.mlp.gate_up_proj.weight", self._fused(
            d, "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight"), exact)
        self._assert_param(model, "layers.0.mlp.down_proj.weight",
                           d("model.layers.0.mlp.down_proj.weight"), exact)
        self._assert_param(model, "layers.1.mlp.experts.3.gate_up_proj.weight",
                           self._fused(
                               d, "model.layers.1.mlp.experts.3.gate_proj.weight",
                               "model.layers.1.mlp.experts.3.up_proj.weight"), exact)
        self._assert_param(model, "layers.1.mlp.experts.3.down_proj.weight",
                           d("model.layers.1.mlp.experts.3.down_proj.weight"), exact)
        self._assert_param(model, "layers.1.mlp.shared_experts.gate_up_proj.weight",
                           self._fused(
                               d, "model.layers.1.mlp.shared_experts.gate_proj.weight",
                               "model.layers.1.mlp.shared_experts.up_proj.weight"),
                           exact)
        # Plain MLA projections (q_b_proj [192, 96] exercises edge tiles).
        for role in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj",
                     "o_proj"):
            self._assert_param(model, f"layers.0.self_attn.{role}.weight",
                               d(f"model.layers.0.self_attn.{role}.weight"), exact)
        # modules_to_not_convert family: exact bf16 originals.
        self._assert_param(model, "embed_tokens.weight",
                           p("model.embed_tokens.weight"), True)
        self._assert_param(model, "lm_head.weight", p("lm_head.weight"), True)
        self._assert_param(model, "norm.weight", p("model.norm.weight"), True)
        self._assert_param(model, "layers.0.input_layernorm.weight",
                           p("model.layers.0.input_layernorm.weight"), True)
        self._assert_param(model, "layers.1.self_attn.kv_a_layernorm.weight",
                           p("model.layers.1.self_attn.kv_a_layernorm.weight"), True)
        self._assert_param(model, "layers.1.mlp.gate.weight",
                           p("model.layers.1.mlp.gate.weight"), True)
        self._assert_param(model, "layers.1.mlp.gate.e_score_correction_bias",
                           p("model.layers.1.mlp.gate.e_score_correction_bias"), True)

    # -- tests --------------------------------------------------------------
    def test_roundtrip_pow2_exact_sharded(self):
        """Sharded-with-index FP8 checkpoint, power-of-2 scales, fp32 load:
        dequant is bit-exact against the independent reference."""
        tensors, deq_ref, plain, mntc = self._fp8_tensors("pow2")
        n_indexer = sum(1 for k in tensors if ".indexer." in k
                        and not k.endswith("_scale_inv"))
        with tempfile.TemporaryDirectory() as tmp:
            self._write_checkpoint(tmp, tensors, mntc, sharded=True)
            with self.assertLogs("tnd.model_loader", level="WARNING") as cm:
                model, _ = self._load(tmp, "float32")
            self._check_roundtrip(model, deq_ref, plain, exact=True)
        text = "\n".join(cm.output)
        # Indexer + MTP families (incl. their FP8 scales) dropped cleanly.
        self.assertIn(
            f"skipped {n_indexer} DSA-indexer tensors (DSA not implemented)", text)
        self.assertIn(
            "skipped 2 MTP-layer tensors (speculative decoding unbuilt)", text)

    def test_roundtrip_amax_scales_single_file(self):
        """Single-safetensors FP8 checkpoint, amax scales, bf16 load: within
        one bf16 rounding step of the reference."""
        tensors, deq_ref, plain, mntc = self._fp8_tensors("amax")
        with tempfile.TemporaryDirectory() as tmp:
            self._write_checkpoint(tmp, tensors, mntc, sharded=False)
            model, _ = self._load(tmp, "bfloat16")
            self._check_roundtrip(model, deq_ref, plain, exact=False)

    def test_modules_to_not_convert_linear_stays_bf16(self):
        """A Linear explicitly listed in modules_to_not_convert keeps its
        plain bf16 tensor (no scale expected, no dequant applied)."""
        exempt = "model.layers.0.self_attn.q_b_proj"
        tensors, deq_ref, plain, mntc = self._fp8_tensors(
            "amax", extra_mntc=(exempt,))
        self.assertNotIn(exempt + ".weight_scale_inv", tensors)
        with tempfile.TemporaryDirectory() as tmp:
            self._write_checkpoint(tmp, tensors, mntc, sharded=False)
            model, _ = self._load(tmp, "bfloat16")
            got = model.layers[0].self_attn.q_b_proj.weight.detach()
            self.assertTrue(
                self.torch.equal(
                    got, self.orig_sd[exempt + ".weight"].to(self.torch.bfloat16)),
                "exempted Linear was not loaded as the untouched bf16 tensor",
            )

    def test_missing_scale_fails_loud(self):
        """A converted key with no sibling weight_scale_inv raises a clear
        error naming both the weight and the missing scale."""
        victim = "model.layers.0.mlp.down_proj.weight"
        tensors, _, _, mntc = self._fp8_tensors("amax", drop_scale_for=victim)
        self.assertIn(victim, tensors)
        self.assertNotIn(victim + "_scale_inv", tensors)
        with tempfile.TemporaryDirectory() as tmp:
            self._write_checkpoint(tmp, tensors, mntc, sharded=False)
            with self.assertRaises(RuntimeError) as cm:
                self._load(tmp, "bfloat16")
        msg = str(cm.exception)
        self.assertIn(victim, msg)
        self.assertIn("weight_scale_inv", msg)

    def test_non_fp8_load_untouched(self):
        """No quantization_config: the plain bf16 path is byte-identical —
        same fused values as loading the unquantized tiny checkpoint."""
        from safetensors.torch import save_file

        tensors = {k: v.to(self.torch.bfloat16)
                   for k, v in self.orig_sd.items()}
        with tempfile.TemporaryDirectory() as tmp:
            self.cfg.save_pretrained(tmp)
            cfg_json_path = os.path.join(tmp, "config.json")
            with open(cfg_json_path) as f:
                cfg_json = json.load(f)
            cfg_json["architectures"] = ["GlmMoeDsaForCausalLM"]
            cfg_json["scoring_func"] = "sigmoid"
            cfg_json["topk_method"] = "noaux_tc"
            with open(cfg_json_path, "w") as f:
                json.dump(cfg_json, f, indent=2)
            save_file(tensors, os.path.join(tmp, "model.safetensors"))
            self.assertNotIn("quantization_config", cfg_json)
            model, _ = self._load(tmp, "bfloat16")

        torch = self.torch
        expected = torch.cat([
            tensors["model.layers.0.mlp.gate_proj.weight"],
            tensors["model.layers.0.mlp.up_proj.weight"],
        ], dim=0)
        self.assertTrue(torch.equal(
            model.layers[0].mlp.gate_up_proj.weight.detach(), expected))
        self.assertTrue(torch.equal(
            model.embed_tokens.weight.detach(),
            tensors["model.embed_tokens.weight"]))


@unittest.skipUnless(_TORCH_OK, _TORCH_SKIP)
class TestExpertResidencyAutoDecision(unittest.TestCase):
    """Routed-expert FP8 residency is derived from the checkpoint, not an env flag."""

    ENV = "TND_EXPERT_FP8_RESIDENT"

    def _decide(self, fp8q, env=None):
        from unittest import mock
        from tnd.config import expert_fp8_resident_for

        clean = {k: v for k, v in os.environ.items() if k != self.ENV}
        if env is not None:
            clean[self.ENV] = env
        with mock.patch.dict(os.environ, clean, clear=True):
            return expert_fp8_resident_for(fp8q)

    def test_decision_from_checkpoint_config(self):
        from tnd.model_loader import _Fp8BlockQuant

        native = _Fp8BlockQuant((128, 128), [], "e4m3")
        on, reason = self._decide(native)
        self.assertTrue(on)
        self.assertIn("UNMEASURED", reason)
        # An explicit env value always wins, in both directions.
        off, reason = self._decide(native, env="0")
        self.assertFalse(off)
        self.assertIn("explicit", reason)
        self.assertTrue(self._decide(None, env="1")[0])
        # BF16 checkpoint (no quantization_config): stays off without the env.
        self.assertFalse(self._decide(None)[0])
        # A different grid or fmt is not the resident expert format.
        self.assertFalse(self._decide(_Fp8BlockQuant((64, 64), [], "e4m3"))[0])
        self.assertFalse(self._decide(_Fp8BlockQuant((128, 128), [], "e5m2"))[0])
        # DeepSeek-V4: ue8m0 `.scale` companions, which the resident builder cannot read.
        from tnd.model_loader import _fp8_block_quant_config
        from types import SimpleNamespace
        v4 = _fp8_block_quant_config(SimpleNamespace(quantization_config={
            "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128],
            "scale_fmt": "ue8m0"}))
        self.assertFalse(self._decide(v4)[0])

    def test_model_check_falls_back_when_residency_cannot_be_built(self):
        """Auto-on must not raise on a dense FP8 model or on edge tiles."""
        import torch.nn as nn
        from unittest import mock
        from tnd.model_loader import _Fp8BlockQuant, _expert_fp8_residency_decision

        class Expert(nn.Module):
            def __init__(self, inter, hidden):
                super().__init__()
                self.gate_up_proj = nn.Linear(hidden, 2 * inter, bias=False, device="meta")
                self.down_proj = nn.Linear(inter, hidden, bias=False, device="meta")

        class Moe(nn.Module):
            def __init__(self, inter, hidden):
                super().__init__()
                self.n_routed_local = 2
                self.experts = nn.ModuleList([Expert(inter, hidden) for _ in range(2)])

        def model_with(inter, hidden):
            m = nn.Module()
            m.moe = Moe(inter, hidden)
            return m

        fp8q = _Fp8BlockQuant((128, 128), [], "e4m3")
        env = {k: v for k, v in os.environ.items() if k != self.ENV}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(_expert_fp8_residency_decision(model_with(128, 256), fp8q)[0])
            on, reason = _expert_fp8_residency_decision(model_with(64, 128), fp8q)
            self.assertFalse(on)
            self.assertIn("do not tile", reason)
            on, reason = _expert_fp8_residency_decision(nn.Linear(4, 4), fp8q)
            self.assertFalse(on)
            self.assertIn("no routed MoE", reason)
        # Explicit =1 keeps the loud Fp8ExpertResidency errors (no silent fallback).
        with mock.patch.dict(os.environ, {**env, self.ENV: "1"}, clear=True):
            self.assertTrue(_expert_fp8_residency_decision(model_with(64, 128), fp8q)[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
