"""A checkpoint this loader cannot read must be refused before it is downloaded.

`_fp8_block_quant_config` returns None for any `quantization_config` it does not
recognise, and `load_model` then proceeds as if the checkpoint were bf16. So a
4-bit checkpoint reaches the weight loop and dies on tensor geometry that names
neither the format nor the cause.

Measured on `nvidia/GLM-5.2-NVFP4` at TP=8: 57 files fetched over
17 minutes onto an 8-GPU node, then

    RuntimeError: TP shard of 'layers.77.mlp.experts.105.down_proj.weight':
      expected 12288 columns from the config geometry, checkpoint has 1024.

1024 is not a sharding bug. NVFP4 packs two 4-bit values per byte, so that
checkpoint stores `moe_intermediate_size` 2048 as 1024 -- read from the repo's own
safetensors header, `gate_proj.weight` is `U8 [2048, 3072]` for `hidden_size` 6144,
with an `F8_E4M3 weight_scale` and two F32 global scales beside it. None of that
layout is implemented in model_loader.py, which handles block-FP8 and nothing else.

These tests read config dicts only -- no torch, no weights -- because the gate
does too. That is the point of it.
"""

from __future__ import annotations

import pathlib
import unittest

LOADER = pathlib.Path(__file__).resolve().parents[1] / "python" / "tnd" / "model_loader.py"


def _gate():
    """Exec just the gate out of model_loader, so the test needs no torch."""
    src = LOADER.read_text(encoding="utf-8")
    start = src.index("_SUPPORTED_CKPT_QUANT_METHODS")
    end = src.index("def load_model(")
    ns: dict = {}
    exec(src[start:end], ns)
    return ns["_reject_unsupported_checkpoint_quant"]


class CheckpointQuantGateTest(unittest.TestCase):
    def setUp(self):
        self.reject = _gate()

    # --- accepted: the two layouts the loader really implements --------------
    def test_unquantized_checkpoint_is_accepted(self):
        self.reject({}, "some/bf16-model")                       # no raise

    def test_block_fp8_is_accepted(self):
        """quant_method 'fp8' + a 2-int weight_block_size is what
        _fp8_block_quant_config parses. zai-org/GLM-5.1-FP8's real config."""
        self.reject({"quantization_config": {
            "quant_method": "fp8", "fmt": "e4m3",
            "weight_block_size": [128, 128]}}, "zai-org/GLM-5.1-FP8")

    # --- refused: everything else -------------------------------------------
    def test_nvfp4_is_refused_and_the_width_is_named(self):
        """nvidia/GLM-5.2-NVFP4's real config: quant_method 'modelopt', with
        num_bits nested under config_groups.group_0.weights."""
        with self.assertRaises(RuntimeError) as cm:
            self.reject({"quantization_config": {
                "quant_method": "modelopt",
                "config_groups": {"group_0": {
                    "weights": {"dynamic": False, "num_bits": 4,
                                "type": "float", "group_size": 16}}}}},
                "nvidia/GLM-5.2-NVFP4")
        msg = str(cm.exception)
        self.assertIn("modelopt", msg)
        self.assertIn("4-bit", msg, "the bit width is the fact an operator needs")
        self.assertIn("nvidia/GLM-5.2-NVFP4", msg)

    def test_awq_style_bits_key_is_also_read(self):
        """awq/gptq spell the width as a top-level `bits`, not under
        config_groups. Both spellings must reach the message."""
        with self.assertRaises(RuntimeError) as cm:
            self.reject({"quantization_config": {"quant_method": "awq", "bits": 4}}, "x/y")
        self.assertIn("4-bit", str(cm.exception))

    def test_an_unknown_method_without_a_width_still_refuses(self):
        """Refusing is keyed on the METHOD, not on parsing a width -- a config
        we cannot read the width of is not thereby loadable."""
        with self.assertRaises(RuntimeError) as cm:
            self.reject({"quantization_config": {"quant_method": "something-new"}}, "x/y")
        self.assertIn("unrecognised weight layout", str(cm.exception))

    def test_eight_bit_compressed_tensors_is_refused_too(self):
        """Not a bit-width judgement: compressed-tensors is a layout this loader
        does not implement at any width."""
        with self.assertRaises(RuntimeError) as cm:
            self.reject({"quantization_config": {
                "quant_method": "compressed-tensors",
                "config_groups": {"group_0": {"weights": {"num_bits": 8}}}}}, "x/y")
        self.assertIn("compressed-tensors", str(cm.exception))

    # --- the message has to do a job ---------------------------------------
    def test_the_message_names_what_IS_supported(self):
        with self.assertRaises(RuntimeError) as cm:
            self.reject({"quantization_config": {"quant_method": "modelopt"}}, "x/y")
        msg = str(cm.exception)
        self.assertIn("block-FP8", msg)
        self.assertIn("bf16", msg)

    def test_the_message_says_why_it_is_fatal_not_slow(self):
        """An operator's first guess at "unsupported quantization" is that it
        will be slow. It will not load at all."""
        with self.assertRaises(RuntimeError) as cm:
            self.reject({"quantization_config": {"quant_method": "modelopt"}}, "x/y")
        self.assertIn("garbage", str(cm.exception).lower() )


class GateRunsBeforeTheDownloadTest(unittest.TestCase):
    """Placement is the whole value: config.json only, before any weight fetch."""

    def setUp(self):
        self.src = LOADER.read_text(encoding="utf-8")

    # ANCHOR ON THE CALL, NOT THE DEF. `str.index` finds the `def` line first --
    # it sits above load_model -- so a naive search proves nothing about order.
    CALL = "\n    _reject_unsupported_checkpoint_quant(raw_config"

    def test_it_is_called_from_load_model(self):
        self.assertIn(self.CALL, self.src,
                      "the gate is defined but never called from load_model")

    def test_it_reads_raw_config_not_the_parsed_one(self):
        """raw_config comes from PretrainedConfig.get_config_dict, which reads
        config.json without needing the architecture registered or the weights
        present."""
        i_raw = self.src.index("raw_config, _ = PretrainedConfig.get_config_dict")
        i_gate = self.src.index(self.CALL)
        self.assertLess(i_raw, i_gate)

    def test_it_runs_before_the_weights_are_touched(self):
        i_gate = self.src.index(self.CALL)
        i_load = self.src.index("_load_weights(")
        self.assertLess(i_gate, i_load,
                        "the gate must precede the weight load, or it saves nothing")


if __name__ == "__main__":
    unittest.main()
