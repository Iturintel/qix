"""A stacked expert buffer counted as loaded when ONE of 256 slices arrived.

WHAT THE GUARD USED TO SAY. `load_v4_weights` reports `unfilled` and the loader
refuses on any entry in it. Per-expert storage puts every expert weight through
that check by state_dict key:

    256 experts x 3 weights x {packed, scale} = 1536 checked keys per layer

Stacked storage has four buffers per layer -- `w13_packed`, `w13_scale`,
`w2_packed`, `w2_scale` -- and the rule was "the layer received ANY slice":

    if layer in layers_with_slices:      # one slice marks all 256 experts
        filled_keys.add(k)

so the guard was 384x weaker on exactly the storage form that needed it most.

WHY IT IS NOT MERELY UNTIDY. The V4 load path calls `model.to_empty(device)`
before filling, so an expert that is never assigned holds UNINITIALISED memory,
not zeros. A MoE missing a fraction of its 256 experts still produces fluent
text -- routing spreads over the rest -- it is just factually wrong, and
nothing reports a problem. The load printed "0 unfilled" and could not have
told the difference.

These tests are GPU-free and checkpoint-free: a two-expert stack, a synthetic
safetensors shard, and one expert deliberately omitted.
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

import torch                                                    # noqa: E402
import torch.nn as nn                                           # noqa: E402
from safetensors.torch import save_file                         # noqa: E402

from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts   # noqa: E402
from tnd.models.deepseek_v4_weights import load_v4_weights            # noqa: E402

DIM, INTER, N_EXPERTS, BLOCK = 32, 32, 4, 32


class _Ffn(nn.Module):
    def __init__(self, se):
        super().__init__()
        self.experts_stacked = se


class _Block(nn.Module):
    def __init__(self, se):
        super().__init__()
        self.ffn = _Ffn(se)


class _Stack(nn.Module):
    """The minimum `load_v4_weights` touches: blocks, state_dict, load_state_dict."""

    def __init__(self, n_layers: int = 1):
        super().__init__()
        self.blocks = nn.ModuleList([
            _Block(V4StackedExperts(N_EXPERTS, DIM, INTER, dtype=torch.float32))
            for _ in range(n_layers)])


def _write_checkpoint(d: str, *, omit: set[tuple[int, str]] = frozenset()) -> str:
    """One shard holding every routed expert weight, minus `omit`.

    Shapes follow the checkpoint's packed form: e2m1 is two values per byte, so
    a `[rows, DIM]` weight is `[rows, DIM // 2]` bytes with one E8M0 scale byte
    per block of `BLOCK` values.
    """
    tensors: dict[str, torch.Tensor] = {}
    for ei in range(N_EXPERTS):
        for which in ("w1", "w2", "w3"):
            if (ei, which) in omit:
                continue
            rows, k = (DIM, INTER) if which == "w2" else (INTER, DIM)
            base = f"layers.0.ffn.experts.{ei}.{which}"
            # int8 is the checkpoint's dtype for routed experts; the byte
            # pattern is what matters, not its signed reading.
            tensors[f"{base}.weight"] = torch.full((rows, k // 2), ei + 1,
                                                   dtype=torch.int8)
            tensors[f"{base}.scale"] = torch.full((rows, k // BLOCK), 127,
                                                 dtype=torch.uint8)
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, os.path.join(d, shard))
    idx = os.path.join(d, "model.safetensors.index.json")
    with open(idx, "w") as f:
        json.dump({"metadata": {"total_size": 0},
                   "weight_map": {k: shard for k in tensors}}, f)
    return idx


def _load(d: str, idx: str, stack):
    return load_v4_weights(stack, idx, d, dtype=torch.float32)


class CompleteLoadTest(unittest.TestCase):

    def test_a_complete_checkpoint_leaves_nothing_unfilled(self):
        """The control. Without this, a guard that always fails would pass the
        test below and break every real load."""
        with tempfile.TemporaryDirectory() as d:
            stack = _Stack()
            rep = _load(d, _write_checkpoint(d), stack)
            self.assertEqual([], rep["unfilled"])
            self.assertEqual([], rep["errors"])
            self.assertEqual([], rep["expert_slice_gaps"])

    def test_a_complete_checkpoint_really_writes_every_expert_row(self):
        """Guards the guard: the tally must track the bytes. Each expert was
        written with the byte `ei + 1`, so the buffer says who arrived."""
        with tempfile.TemporaryDirectory() as d:
            stack = _Stack()
            _load(d, _write_checkpoint(d), stack)
            se = stack.blocks[0].ffn.experts_stacked
            for ei in range(N_EXPERTS):
                self.assertTrue(bool((se.w13_packed[ei] == ei + 1).all()),
                                f"expert {ei} w13 rows were not written")
                self.assertTrue(bool((se.w2_packed[ei] == ei + 1).all()),
                                f"expert {ei} w2 rows were not written")


class MissingExpertIsRefusedTest(unittest.TestCase):
    """THE REGRESSION. One absent expert out of four must not read as loaded."""

    def test_one_missing_expert_weight_is_reported_unfilled(self):
        with tempfile.TemporaryDirectory() as d:
            stack = _Stack()
            idx = _write_checkpoint(d, omit={(2, "w1")})
            rep = _load(d, idx, stack)
            self.assertNotEqual(
                [], rep["unfilled"],
                "an expert that was never assigned holds to_empty() garbage; "
                "reporting the load complete is the bug this pins")
            self.assertTrue(any("w13" in k for k in rep["unfilled"]),
                            f"w1 lives in w13_*; unfilled was {rep['unfilled']}")

    def test_the_report_names_the_missing_expert_id(self):
        """"Some expert is missing" costs another node-hour to localise."""
        with tempfile.TemporaryDirectory() as d:
            stack = _Stack()
            rep = _load(d, _write_checkpoint(d, omit={(2, "w1")}), stack)
            gaps = " ".join(rep["expert_slice_gaps"])
            self.assertIn("w1", gaps)
            self.assertIn(f"{N_EXPERTS - 1}/{N_EXPERTS}", gaps)
            self.assertIn("2", gaps, f"expert id 2 should be named: {gaps}")

    def test_a_missing_w2_hits_only_the_w2_buffers(self):
        """w1/w3 share `w13_*` and w2 has its own pair. A shortfall must not
        smear across buffers it does not belong to, or the report misdirects."""
        with tempfile.TemporaryDirectory() as d:
            stack = _Stack()
            rep = _load(d, _write_checkpoint(d, omit={(0, "w2")}), stack)
            unfilled = rep["unfilled"]
            self.assertTrue(all("w2_" in k for k in unfilled),
                            f"only w2 buffers should be short: {unfilled}")
            self.assertEqual(2, len(unfilled), "w2_packed and w2_scale")

    def test_a_layer_with_no_experts_at_all_is_still_caught(self):
        """The one case the old rule did catch -- it must keep working."""
        with tempfile.TemporaryDirectory() as d:
            stack = _Stack(n_layers=2)          # checkpoint only has layer 0
            rep = _load(d, _write_checkpoint(d), stack)
            self.assertTrue(any(k.startswith("blocks.1.") for k in rep["unfilled"]),
                            f"layer 1 got nothing: {rep['unfilled']}")

    def test_the_loader_raises_and_the_message_carries_the_gap(self):
        """`load_v4_weights_for_model` is what the server calls; the refusal
        has to be actionable there, not just in the report dict."""
        from tnd.models.deepseek_v4_weights import load_v4_weights_for_model
        with tempfile.TemporaryDirectory() as d:
            _write_checkpoint(d, omit={(3, "w3")})
            with self.assertRaises(RuntimeError) as cm:
                load_v4_weights_for_model(_Stack(), d, torch.float32)
            msg = str(cm.exception)
            self.assertIn("slice gaps", msg.lower())
            self.assertIn("w3", msg)


class GuardStrengthTest(unittest.TestCase):

    def test_the_any_slice_rule_is_gone(self):
        """Anchored on the operative line. A future refactor that restores
        "any slice marks the layer" would pass every test above only if it
        also stopped counting -- so pin the absence directly."""
        src = open(os.path.join(_REPO, "python", "tnd", "models",
                                "deepseek_v4_weights.py")).read()
        body = "\n".join(l for l in src.splitlines()
                         if not l.lstrip().startswith("#"))
        self.assertNotIn("layers_with_slices", body,
                         "the per-layer 'any slice' rule is back")
        self.assertIn("slice_ids", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
