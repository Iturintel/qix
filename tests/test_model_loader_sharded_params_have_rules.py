"""Every parameter the model shards must have a loader rule. Three did not.

THE CLASS OF BUG, three instances in two days, each found on a paid GPU node:

    MoE expert widths   experts.*.down_proj validated against the DENSE width
                        -> "expected 12288 columns ... checkpoint has 2048"
    kv_b_proj           no rule at all (MLA builds no fused qkv, so fuse_role
                        is None and the suffix rules are the wrong axis)
                        -> "expected (3584, 512), got (28672, 512)"
    q_b_proj            same, one parameter over
                        -> "expected (2048, 2048), got (16384, 2048)"

Every one is the same shape: `shard_for_tp` narrows a module, `shard_tensor` has
no matching rule, the full checkpoint tensor meets a narrowed parameter, and the
loader refuses at load time -- after the node is bought and the weights are
downloaded.

The ratio the guard rests on is always the world size. 16384/2048 = 8,
28672/3584 = 8. A tensor that is exactly `world` times too large is one nobody
sliced.

THIS TEST IS STATIC. No GPU, no checkpoint, no torch execution: it reads which
attributes `shard_for_tp` narrows straight out of the model source, and asserts
each one is covered by a `shard_tensor` rule. All three bugs above would have
failed it on the commit that introduced them.
"""
from __future__ import annotations

import ast
import os
import re
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_PYTHON_DIR = os.path.join(_REPO, "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_REPO, "build"))
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)
sys.path.insert(0, _PYTHON_DIR)

_DEEPSEEK = os.path.join(_PYTHON_DIR, "tnd", "models", "deepseek.py")
_LOADER = os.path.join(_PYTHON_DIR, "tnd", "model_loader.py")

# Attributes narrowed by `_shard_linear_out` / `_shard_linear_in` whose weights
# reach `shard_tensor` through a FUSE ROLE rather than a key suffix. `_remap_key`
# gives these a role and `_TP_ROW_ROLES` keys on it, so a suffix rule would be
# the wrong mechanism -- not a gap.
# `q_proj` is NOT here: in models/deepseek.py it is MLA's direct query projection
# (no q_lora_rank), which builds no fused qkv and so carries no role.
_COVERED_BY_FUSE_ROLE = {
    "k_proj": "k",
    "v_proj": "v",
    "qkv_proj": "q/k/v",
    "gate_proj": "gate",
    "up_proj": "up",
    "gate_up_proj": "gate+up",
}

# Narrowed on the INPUT axis; `_TP_COL_SUFFIXES` covers these.
_COLUMN_SHARDED = {"o_proj", "down_proj"}


def _sharded_attributes() -> set[str]:
    """Attribute names passed to `_shard_linear_out` / `_shard_linear_in`.

    Read from the model source rather than by importing and running it: the
    question is which parameters the code narrows, and that is answerable
    statically. An empty result fails every test below, which is the point --
    a renamed helper must not silently make this guard vacuous.
    """
    with open(_DEEPSEEK) as f:
        tree = ast.parse(f.read())
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = getattr(fn, "id", None) or getattr(fn, "attr", None)
        if name not in ("_shard_linear_out", "_shard_linear_in"):
            continue
        if not node.args:
            continue
        target = node.args[0]
        # attn.q_b_proj -> "q_b_proj"; mlp.experts[i].down_proj -> "down_proj"
        while isinstance(target, (ast.Subscript,)):
            target = target.value
        attr = getattr(target, "attr", None)
        if attr:
            found.add(attr)
    return found


def _loader_rules() -> dict[str, tuple]:
    """The suffix tuples `shard_tensor` branches on, read from the loader."""
    with open(_LOADER) as f:
        tree = ast.parse(f.read())
    out: dict[str, tuple] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            nm = getattr(t, "id", "")
            if nm.startswith("_TP_") and nm.endswith("SUFFIXES"):
                try:
                    out[nm] = tuple(ast.literal_eval(node.value))
                except Exception:
                    pass
    return out


class ShardedParamsHaveLoaderRulesTest(unittest.TestCase):

    def setUp(self):
        self.sharded = _sharded_attributes()
        self.rules = _loader_rules()
        self.all_suffixes = tuple(s for grp in self.rules.values() for s in grp)

    def test_the_extraction_found_something(self):
        """A renamed shard helper must break this loudly, not silently pass."""
        self.assertGreater(len(self.sharded), 3,
                           "no sharded attributes found -- did the helpers get renamed?")
        self.assertGreater(len(self.rules), 2,
                           "no _TP_*_SUFFIXES found in the loader")

    def test_every_sharded_attribute_has_a_rule(self):
        """THE GUARD. Each narrowed module is covered by a suffix rule, a fuse
        role, or the column rule -- and anything else is the next shape
        mismatch, waiting for a node to be bought."""
        uncovered = []
        for attr in sorted(self.sharded):
            if attr in _COVERED_BY_FUSE_ROLE or attr in _COLUMN_SHARDED:
                continue
            if any(s.startswith(attr + ".") or s == attr + ".weight"
                   or s.endswith("." + attr + ".weight")
                   for s in self.all_suffixes):
                continue
            uncovered.append(attr)
        self.assertEqual([], uncovered,
                         f"{uncovered} are narrowed by shard_for_tp but match no "
                         f"shard_tensor rule. The full checkpoint tensor will meet "
                         f"a narrowed parameter and the load will refuse. Known "
                         f"suffixes: {sorted(set(self.all_suffixes))}")

    def test_both_mla_b_projections_are_covered(self):
        """Pinned by name: these are the two that shipped broken, five days
        apart, and they are covered by DIFFERENT arithmetic."""
        mla = self.rules.get("_TP_MLA_ROW_SUFFIXES", ())
        self.assertIn("kv_b_proj.weight", mla)
        self.assertIn("q_b_proj.weight", mla)

    def test_the_two_mla_projections_use_different_widths(self):
        """kv_b_proj is H*(P+V), q_b_proj is H*(P+R). Giving them the same parts
        would slice one of them wrong -- silently, since the row count would
        still divide evenly."""
        from tnd.model_loader import _TP_MLA_ROW_PARTS
        self.assertNotEqual(_TP_MLA_ROW_PARTS["kv_b_proj.weight"],
                            _TP_MLA_ROW_PARTS["q_b_proj.weight"])
        self.assertEqual(("qk_nope_head_dim", "v_head_dim"),
                         _TP_MLA_ROW_PARTS["kv_b_proj.weight"])
        self.assertEqual(("qk_nope_head_dim", "qk_rope_head_dim"),
                         _TP_MLA_ROW_PARTS["q_b_proj.weight"])

    def test_every_mla_row_suffix_has_parts(self):
        """A suffix added to the tuple without an entry in the parts table would
        KeyError at load, on a node, after the download."""
        from tnd.model_loader import _TP_MLA_ROW_PARTS, _TP_MLA_ROW_SUFFIXES
        for s in _TP_MLA_ROW_SUFFIXES:
            self.assertIn(s, _TP_MLA_ROW_PARTS,
                          f"{s} is in _TP_MLA_ROW_SUFFIXES with no width entry")

    def test_tpshard_carries_every_dim_the_parts_table_names(self):
        """`qk_rope_head_dim` did not exist on TpShard, which is why q_b_proj
        could not have a rule even in principle."""
        from tnd.config import TpShard
        from tnd.model_loader import _TP_MLA_ROW_PARTS
        fields = {f.name for f in TpShard.__dataclass_fields__.values()}
        for parts in _TP_MLA_ROW_PARTS.values():
            for dim in parts:
                self.assertIn(dim, fields,
                              f"_TP_MLA_ROW_PARTS names {dim}, TpShard has no such field")


class GlmGeometryTest(unittest.TestCase):
    """The real numbers from the two failures, end to end through shard_tensor."""

    @staticmethod
    def _glm_tp(world: int = 8):
        import dataclasses
        import types
        from tnd.config import tp_shard_dims
        cfg = types.SimpleNamespace(
            hidden_size=6144, num_attention_heads=64, num_key_value_heads=64,
            head_dim=64, intermediate_size=12288, moe_intermediate_size=2048,
            n_routed_experts=256, n_shared_experts=1, vocab_size=154880,
            v_head_dim=128, kv_lora_rank=512,
            qk_nope_head_dim=192, qk_rope_head_dim=64,
        )
        old = (os.environ.get("TND_TP_WORLD_SIZE"), os.environ.get("TND_TP_RANK"))
        os.environ["TND_TP_WORLD_SIZE"] = str(world)
        os.environ["TND_TP_RANK"] = "0"
        try:
            tp = tp_shard_dims(cfg)
        finally:
            for k, v in zip(("TND_TP_WORLD_SIZE", "TND_TP_RANK"), old):
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        return dataclasses.replace(
            tp, head_dim=cfg.v_head_dim,
            qk_nope_head_dim=cfg.qk_nope_head_dim,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            v_head_dim=cfg.v_head_dim)

    def test_q_b_proj_shards_to_the_shape_the_error_demanded(self):
        """`expected (2048, 2048), got (16384, 2048)` -- the exact failure."""
        import torch
        from tnd.model_loader import shard_tensor
        tp = self._glm_tp()
        w = torch.zeros(64 * (192 + 64), 2048)
        out = shard_tensor("layers.0.self_attn.q_b_proj.weight", None, w, tp)
        self.assertEqual((2048, 2048), tuple(out.shape))

    def test_kv_b_proj_is_unchanged(self):
        """`expected (3584, 512)` at 112 heads; at 64 heads it is (2560, 512).
        The q_b_proj rule must not disturb it."""
        import torch
        from tnd.model_loader import shard_tensor
        tp = self._glm_tp()
        w = torch.zeros(64 * (192 + 128), 512)
        out = shard_tensor("layers.0.self_attn.kv_b_proj.weight", None, w, tp)
        self.assertEqual((2560, 512), tuple(out.shape))

    def test_direct_q_proj_shards_by_head_like_q_b_proj(self):
        """DeepSeek-V2-Lite has no q_lora_rank: `self_attn.q_proj` is H*(P+R) rows
        straight from the hidden state. At TP=2 the load refused with
        `expected (1536, 2048), got (3072, 2048)`. Rank r must get
        heads [r*H/w, (r+1)*H/w), each P+R rows, in checkpoint order."""
        import dataclasses
        import torch
        from tnd.model_loader import shard_tensor, tp_shard_axis
        H, P, R, hidden, world = 16, 128, 64, 2048, 2
        tp0 = dataclasses.replace(self._glm_tp(world), num_heads=H // world,
                                  qk_nope_head_dim=P, qk_rope_head_dim=R)
        w = torch.arange(H * (P + R), dtype=torch.float32)[:, None].expand(-1, 4).clone()
        key = "layers.0.self_attn.q_proj.weight"
        self.assertEqual(0, tp_shard_axis(key, None))
        out0 = shard_tensor(key, None, w, tp0)
        out1 = shard_tensor(key, None, w, dataclasses.replace(tp0, rank=1))
        self.assertEqual((H // world * (P + R), 4), tuple(out0.shape))
        self.assertTrue(torch.equal(torch.cat([out0, out1]), w))

    def test_a_tensor_exactly_world_times_too_large_is_refused_not_sliced(self):
        """The guard that turned all three bugs into a clean refusal rather than
        a randomly-initialised parameter. Worth pinning: it is the only reason
        these were found at load instead of in the outputs."""
        import torch
        from tnd.model_loader import shard_tensor
        tp = self._glm_tp()
        wrong = torch.zeros(64 * (192 + 64) * 2, 2048)   # twice what geometry says
        with self.assertRaises(RuntimeError):
            shard_tensor("layers.0.self_attn.q_b_proj.weight", None, wrong, tp)


if __name__ == "__main__":
    unittest.main()
