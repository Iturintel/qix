"""Two loader defects that let 149 GiB of correct weights produce wrong output.

Both cost a full stage-and-load on a rented B300 (2026-09-08), and both are
GENERAL -- neither is specific to DeepSeek-V4.

1. A COMPLEX BUFFER CAST TO A REAL DTYPE.

   `load_model` finished with `model.to(device=device, dtype=torch_dtype)`.
   `nn.Module.to()` passes the dtype through for complex tensors too, so
   bfloat16 DISCARDS THE IMAGINARY PART. torch says so and continues:

       UserWarning: Casting complex values to real discards the imaginary part

   V4's RoPE tables are complex `freqs_cis`, so every rotation on every layer
   was wrong while every shape, dtype and finite-value check still passed. The
   model loaded clean -- 67,247 tensors, 0 unfilled -- served fluently, and said
   "The capital of France is the capital of the country of the United States of
   America." With the cast fixed, the same weights answer " Paris."

   Any model with complex buffers had this.

2. A REPO ID TREATED AS A DIRECTORY.

   `_name_or_path` is a repo id after `from_pretrained("org/model")`, which is
   how a server loads a model -- so `os.path.isdir(path)` is false exactly on
   the common path, and `os.path.join(repo_id, "model.safetensors.index.json")`
   builds a relative path that exists nowhere. The weights were staged, cached
   and complete, and the loader could not see them.

Both resolve through the HF cache with `local_files_only`, so they work under
`HF_HUB_OFFLINE=1` -- which is how benchmark nodes run, and why a network
fallback would be the wrong fix.

No GPU, no checkpoint: the complex-cast tests use a two-buffer module, and the
path tests use a temporary directory.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))

import torch                                                            # noqa: E402
import torch.nn as nn                                                   # noqa: E402


class _Tiny(nn.Module):
    """A module shaped like the thing that broke: complex buffer, real weight,
    integer buffer."""

    def __init__(self):
        super().__init__()
        self.register_buffer("freqs_cis",
                             torch.polar(torch.ones(8), torch.arange(8.0)))
        self.register_buffer("block_table", torch.arange(4, dtype=torch.int32))
        self.lin = nn.Linear(8, 8)


def _cast(module, device, dtype):
    """The loader's per-tensor cast, as `load_model` now performs it."""
    def conv(t):
        if t.is_complex() or not t.is_floating_point():
            return t.to(device=device)
        return t.to(device=device, dtype=dtype)
    return module._apply(conv)


class ComplexBuffersSurviveTheCastTest(unittest.TestCase):

    def test_a_complex_buffer_keeps_its_dtype_and_its_bytes(self):
        m = _Tiny()
        before = m.freqs_cis.clone()
        _cast(m, "cpu", torch.bfloat16)
        self.assertTrue(m.freqs_cis.is_complex(),
                        f"freqs_cis became {m.freqs_cis.dtype} -- the imaginary "
                        f"part is gone and every rotation is wrong")
        self.assertTrue(torch.equal(m.freqs_cis, before))

    def test_the_blanket_cast_really_does_destroy_it(self):
        """Guards the test above from passing for a wrong reason. If torch ever
        stops flattening complex here, this fails and the guard can go."""
        m = _Tiny()
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = m.to(dtype=torch.bfloat16)
        self.assertFalse(m.freqs_cis.is_complex(),
                         "torch no longer flattens complex on .to(dtype=...)")

    def test_real_weights_are_still_converted(self):
        m = _Tiny()
        _cast(m, "cpu", torch.bfloat16)
        self.assertEqual(torch.bfloat16, m.lin.weight.dtype)

    def test_integer_buffers_are_left_alone(self):
        """A block table or an expert id was never meant to be touched by a
        dtype cast; the old blanket call would have left them int32 by luck of
        `is_floating_point`, and now it is explicit."""
        m = _Tiny()
        _cast(m, "cpu", torch.bfloat16)
        self.assertEqual(torch.int32, m.block_table.dtype)

    def test_the_loader_uses_the_per_tensor_cast(self):
        src = open(os.path.join(_REPO, "python", "tnd", "model_loader.py")).read()
        body = "\n".join(l for l in src.splitlines()
                         if not l.lstrip().startswith("#"))
        self.assertIn("_to_device_preserving_complex", body)
        self.assertNotIn("model = model.to(device=device, dtype=torch_dtype)",
                         body, "the blanket cast is back")


class RepoIdResolutionTest(unittest.TestCase):

    def test_a_directory_still_resolves_to_itself(self):
        from tnd.models.deepseek_v4_weights import resolve_snapshot_dir
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(d, resolve_snapshot_dir(d))

    def test_an_unknown_repo_is_refused_with_advice(self):
        from tnd.models.deepseek_v4_weights import resolve_snapshot_dir
        with self.assertRaises(FileNotFoundError) as cm:
            resolve_snapshot_dir("no-such-org/no-such-model-xyz")
        msg = str(cm.exception)
        self.assertIn("neither a directory nor a cached snapshot", msg)
        self.assertIn("stage them first", msg)

    def test_v4_field_reads_a_config_from_a_directory(self):
        from tnd.models.deepseek_v4 import v4_field
        import types
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump({"compress_ratios": [0, 4, 128], "other": 1}, f)
            cfg = types.SimpleNamespace(_name_or_path=d)
            self.assertEqual([0, 4, 128], v4_field(cfg, "compress_ratios"))

    def test_v4_field_tries_the_hub_cache_for_a_repo_id(self):
        """The case that failed: a repo id is not a directory, and the old code
        gave up there. Asserted structurally so it holds without a cached
        model present."""
        src = open(os.path.join(_REPO, "python", "tnd", "models",
                                "deepseek_v4.py")).read()
        i = src.index("def v4_field")
        j = src.index("def compress_ratios_of")
        body = src[i:j]
        self.assertIn("try_to_load_from_cache", body)

    def test_neither_resolver_reaches_the_network(self):
        """Benchmark nodes run HF_HUB_OFFLINE=1; a resolver that downloads would
        turn a cache miss into a hang or a rate-limit."""
        w = open(os.path.join(_REPO, "python", "tnd", "models",
                              "deepseek_v4_weights.py")).read()
        i = w.index("def resolve_snapshot_dir")
        block = w[i:i + 1400]
        self.assertIn("local_files_only=True", block)

    def test_v4_field_returns_the_default_when_nothing_resolves(self):
        from tnd.models.deepseek_v4 import v4_field
        import types
        cfg = types.SimpleNamespace(_name_or_path="no-such-org/no-such-model-xyz")
        self.assertEqual("D", v4_field(cfg, "compress_ratios", "D"))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class DtypeAutoResolvesAStringTest(unittest.TestCase):
    """`_resolve_dtype("auto", config)` with the checkpoint's dtype as a STRING.

    transformers converts ``torch_dtype`` to a `torch.dtype` only when it can
    see torch; on 2026-09-24 a broken torch dist-info left it the string
    "bfloat16", the loader fell back to float16, and DeepSeek-V4 served with
    every fused (bf16-gated) path off. A string must resolve; only an absent or
    unknown field falls back.
    """

    def _cfg(self, **kw):
        import types
        return types.SimpleNamespace(**kw)

    def test_a_string_bfloat16_resolves(self):
        from tnd.model_loader import _resolve_dtype
        self.assertEqual(_resolve_dtype("auto", self._cfg(torch_dtype="bfloat16")), torch.bfloat16)

    def test_a_torch_prefixed_string_resolves(self):
        from tnd.model_loader import _resolve_dtype
        self.assertEqual(_resolve_dtype("auto", self._cfg(torch_dtype="torch.float32")), torch.float32)

    def test_a_real_dtype_still_passes_through(self):
        from tnd.model_loader import _resolve_dtype
        self.assertEqual(_resolve_dtype("auto", self._cfg(torch_dtype=torch.bfloat16)), torch.bfloat16)

    def test_the_new_dtype_field_is_read_when_torch_dtype_is_absent(self):
        from tnd.model_loader import _resolve_dtype
        self.assertEqual(_resolve_dtype("auto", self._cfg(torch_dtype=None, dtype="bfloat16")),
                         torch.bfloat16)

    def test_no_declared_dtype_falls_back_to_float16_loudly(self):
        from tnd.model_loader import _resolve_dtype
        with self.assertLogs("tnd.model_loader", level="WARNING") as cm:
            self.assertEqual(_resolve_dtype("auto", self._cfg()), torch.float16)
        self.assertTrue(any("using float16" in m for m in cm.output))

    def test_an_explicit_dtype_ignores_the_config(self):
        from tnd.model_loader import _resolve_dtype
        self.assertEqual(_resolve_dtype("float16", self._cfg(torch_dtype="bfloat16")), torch.float16)

    def test_a_quantized_checkpoint_with_no_declared_dtype_falls_back_to_bfloat16(self):
        """gpt-oss-120b states `quant_method: "mxfp4"` and no dtype.

        Autobench run 20261121165943 died at its first expert call with
        `moe_grouped_gemm_w4a16_sm90: x must be contiguous bf16 [R, Kx]` because the
        fallback chose float16. A declared quantization means the activations are read
        in bf16."""
        from tnd.model_loader import _resolve_dtype
        cfg = self._cfg(quantization_config={"quant_method": "mxfp4"})
        with self.assertLogs("tnd.model_loader", level="WARNING") as cm:
            self.assertEqual(_resolve_dtype("auto", cfg), torch.bfloat16)
        self.assertTrue(any("using bfloat16" in m and "mxfp4" in m for m in cm.output))

    def test_the_text_tower_s_quantization_counts_too(self):
        """A multimodal wrapper states it on the text tower only (Kimi-K2.7-Code), the
        same reason `_checkpoint_quant_config` looks in both places."""
        from tnd.model_loader import _resolve_dtype
        cfg = self._cfg(text_config=self._cfg(quantization_config={"quant_method": "fp8"}))
        self.assertEqual(_resolve_dtype("auto", cfg), torch.bfloat16)

    def test_a_declared_dtype_still_wins_over_the_quantization_rule(self):
        """The rule is a FALLBACK. A checkpoint that says float16 gets float16, quantized
        or not, so this cannot silently change a model that already declares its dtype."""
        from tnd.model_loader import _resolve_dtype
        cfg = self._cfg(torch_dtype="float16", quantization_config={"quant_method": "mxfp4"})
        self.assertEqual(_resolve_dtype("auto", cfg), torch.float16)

    def test_an_empty_or_odd_quantization_config_is_not_a_quantization(self):
        from tnd.model_loader import _resolve_dtype
        for qcfg in ({}, {"quant_method": ""}, {"quant_method": None}, None, "mxfp4"):
            with self.subTest(qcfg=qcfg):
                self.assertEqual(
                    _resolve_dtype("auto", self._cfg(quantization_config=qcfg)), torch.float16)
