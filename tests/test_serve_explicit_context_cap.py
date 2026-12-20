"""An explicit --max-blocks-per-seq is held to the model's position table.

TinyLlama declares 2048 positions. With --max-blocks-per-seq 256 at block 16 (4096
tokens) the server indexed the rotary cache out of bounds and died on a device assert:
at start on 2 GPUs (the start-up memory probe ran a 4096-token prompt), on the first
long prompt on one GPU."""
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))


def _cfg(max_pos, rope_scaling=None):
    return types.SimpleNamespace(max_position_embeddings=max_pos, rope_scaling=rope_scaling)


def _cap(cfg, bs=16):
    from tnd.serve import model_position_cap_blocks
    return model_position_cap_blocks(cfg, bs)


class ExplicitContextCapTest(unittest.TestCase):

    def test_past_the_table_is_lowered_with_a_reason(self):
        from tnd.serve import clamp_explicit_max_blocks_per_seq
        blocks, why = clamp_explicit_max_blocks_per_seq(256, _cfg(2048), 16)
        self.assertEqual(128, blocks)
        self.assertIn("Lowered to 128 blocks", why)

    def test_inside_the_table_is_kept(self):
        from tnd.serve import clamp_explicit_max_blocks_per_seq
        self.assertEqual((2048, None), clamp_explicit_max_blocks_per_seq(2048, _cfg(202752), 16))

    def test_rope_scaling_factor_extends_the_table(self):
        from tnd.serve import clamp_explicit_max_blocks_per_seq
        cfg = _cfg(32768, {"type": "yarn", "factor": 4.0})
        self.assertEqual((8192, None), clamp_explicit_max_blocks_per_seq(8192, cfg, 16))

    def test_no_declared_window_keeps_the_operator_value(self):
        from tnd.serve import clamp_explicit_max_blocks_per_seq
        self.assertEqual((4096, None), clamp_explicit_max_blocks_per_seq(4096, _cfg(None), 16))

    def test_auto_config_reads_the_clamped_cap(self):
        # Auto-config divides the KV pool by a per-row length capped at this value; the raw
        # 4096 tokens let it assume rows twice as long as TinyLlama can hold.
        from tnd.serve import _auto_seq_cap_tokens, per_seq_cap_blocks
        args = types.SimpleNamespace(max_blocks_per_seq=256)
        self.assertEqual(2048, _auto_seq_cap_tokens(args, _cfg(2048), 16))
        self.assertEqual(128, per_seq_cap_blocks(args, _cfg(2048), 16))

    def test_the_cap_is_the_table_get_rope_builds(self):
        # Each case: the rotary table `tnd.rotary_embedding.get_rope` builds, in tokens.
        llama31 = _cfg(131072, {"rope_type": "llama3", "factor": 8.0,
                                "original_max_position_embeddings": 8192})
        self.assertEqual(131072 // 16, _cap(llama31))
        gptoss = _cfg(131072, {"rope_type": "yarn", "factor": 32.0,
                               "original_max_position_embeddings": 4096})
        self.assertEqual(131072 // 16, _cap(gptoss))
        dsv3 = _cfg(163840, {"type": "yarn", "factor": 40,
                             "original_max_position_embeddings": 4096})
        self.assertEqual(163840 // 16, _cap(dsv3))
        self.assertEqual(4096 // 16, _cap(_cfg(4096, {"type": "linear", "factor": 4.0})))
        self.assertEqual(16384 // 16, _cap(_cfg(4096, {"type": "dynamic", "factor": 4.0})))

    def test_a_wrapper_is_read_through_text_config(self):
        wrapper = types.SimpleNamespace(text_config=_cfg(262144))
        self.assertEqual(262144 // 16, _cap(wrapper))

    def test_a_partial_last_block_is_dropped(self):
        self.assertEqual(2, _cap(_cfg(40), 16))


if __name__ == "__main__":
    unittest.main()
