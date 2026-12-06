"""gpt-oss's MoE block: MXFP4 experts, top-4 router, clamped SwiGLU (step G1a).

CPU only, no GPU, no `transformers`, no download, no skips — `tests/CORE_TESTS.txt` forbids a skip.
The sm_90 grouped GEMM cannot run here, so the block takes `allow_oracle=True` and goes through
`moe_gemm.reference_grouped_mxfp4`.

The oracle in this file reads the **interleaved** checkpoint layout with `[0::2]` and `[1::2]`, one
token and one expert at a time, in fp32. It never calls `deinterleave_gate_up`. That is the point:
the gate/up de-interleave is a permutation inside one tensor, so no shape check can catch it being
reversed, and only an independently written oracle can.
"""

from __future__ import annotations

import sys
import types
import unittest
import unittest.mock
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from tnd.kernels import moe_gemm                                      # noqa: E402
from tnd.models import gpt_oss                                       # noqa: E402
from tnd.models.deepseek_v4_quant import dequant_mxfp4                # noqa: E402
from tnd.models.gpt_oss import (                                      # noqa: E402
    EXPERT_SUFFIXES, SWIGLU_ALPHA, GptOssMoE, GptOssMxFp4Experts, GptOssMxFp4Residency,
    clamped_swiglu, deinterleave_gate_up, flatten_mxfp4_blocks, load_expert_stack, route_top_k,
)

E, HIDDEN, INTER, TOKENS, TOP_K, LIMIT = 4, 64, 64, 5, 2, 7.0


def config(**overrides) -> types.SimpleNamespace:
    """A tiny gpt-oss config. `SimpleNamespace`, because CI installs no `transformers`."""
    base = dict(hidden_size=HIDDEN, intermediate_size=INTER, num_local_experts=E,
                num_experts_per_tok=TOP_K, swiglu_limit=LIMIT)
    base.update(overrides)
    return types.SimpleNamespace(**base)


def mxfp4_stack(rows: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random packed experts in the checkpoint's 4-D block form, plus scales and bias.

    Scale bytes stay in 118..127 (2**-9 .. 2**0), the range `tests/test_moe_gemm_sm90_gpu.py` uses
    to keep the products inside bf16.
    """
    gen = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (E, rows, k // 32, 16), dtype=torch.uint8, generator=gen)
    scales = torch.randint(118, 128, (E, rows, k // 32), dtype=torch.uint8, generator=gen)
    bias = torch.randn(E, rows, generator=gen) * 0.1
    return blocks, scales, bias


def reference_moe(x, router_w, router_b, gu, dn, top_k=TOP_K, limit=LIMIT) -> torch.Tensor:
    """Brute force, per token and per selected expert, from the INTERLEAVED layout."""
    gu_blocks, gu_scales, gu_bias = gu
    dn_blocks, dn_scales, dn_bias = dn
    gu_flat, dn_flat = flatten_mxfp4_blocks(gu_blocks), flatten_mxfp4_blocks(dn_blocks)
    w_gu = torch.stack([dequant_mxfp4(gu_flat[e], gu_scales[e], 32, torch.float32)
                        for e in range(E)])
    w_dn = torch.stack([dequant_mxfp4(dn_flat[e], dn_scales[e], 32, torch.float32)
                        for e in range(E)])

    logits = x.float() @ router_w.T.float() + router_b.float()
    sel_w, sel_i = torch.topk(logits, top_k, dim=-1)
    sel_w = torch.softmax(sel_w, dim=-1)

    out = torch.zeros(x.shape[0], w_dn.shape[1], dtype=torch.float32)
    for t in range(x.shape[0]):
        for s in range(top_k):
            e = int(sel_i[t, s])
            gate_up = w_gu[e] @ x[t].float() + gu_bias[e].float()
            gate = gate_up[0::2].clamp(max=limit)          # even rows are gate
            up = gate_up[1::2].clamp(min=-limit, max=limit)
            hidden = gate * torch.sigmoid(gate * SWIGLU_ALPHA) * (up + 1.0)
            out[t] += float(sel_w[t, s]) * (w_dn[e] @ hidden + dn_bias[e].float())
    return out


def built_block(seed: int = 7):
    """A loaded `GptOssMoE` and the raw interleaved stacks the oracle reads."""
    torch.manual_seed(seed)
    moe = GptOssMoE(config())
    gu = mxfp4_stack(2 * INTER, HIDDEN, seed)
    dn = mxfp4_stack(HIDDEN, INTER, seed + 1)
    moe.experts.load(gate_up_blocks=gu[0], gate_up_scales=gu[1], gate_up_bias=gu[2],
                     down_blocks=dn[0], down_scales=dn[1], down_bias=dn[2])
    return moe, gu, dn


class GptOssMoEParityTest(unittest.TestCase):
    """The case the change makes true: the block equals a hand-written gpt-oss FFN."""

    def test_the_block_matches_a_brute_force_oracle(self):
        moe, gu, dn = built_block()
        x = torch.randn(TOKENS, HIDDEN)
        got = moe(x, allow_oracle=True)
        want = reference_moe(x, moe.router.weight.detach(), moe.router.bias.detach(), gu, dn)
        self.assertEqual(got.shape, (TOKENS, HIDDEN))
        torch.testing.assert_close(got.float(), want, rtol=1e-4, atol=1e-4)

    def test_a_reversed_gate_up_split_would_fail_this_test(self):
        """Proves the parity test has teeth: swapping the halves changes the output.

        Without this, a de-interleave bug and a correct de-interleave could both pass, because
        every shape stays the same either way.
        """
        moe, _, _ = built_block()
        x = torch.randn(TOKENS, HIDDEN)
        good = moe(x, allow_oracle=True)
        half = moe.experts.intermediate_size
        swapped = torch.cat([moe.experts.gate_up_blocks[:, half:],
                             moe.experts.gate_up_blocks[:, :half]], dim=1).contiguous()
        moe.experts.gate_up_blocks = swapped
        self.assertFalse(torch.allclose(moe(x, allow_oracle=True), good, rtol=1e-3, atol=1e-3))

    def test_every_token_routed_to_one_expert_leaves_the_others_empty(self):
        """Boundary: `E - 1` experts own no rows, and the empty groups contribute nothing."""
        moe, gu, dn = built_block()
        x = torch.randn(TOKENS, HIDDEN)
        with torch.no_grad():                      # force expert 0 to win every slot
            moe.router.weight.zero_()
            moe.router.bias.zero_()
            moe.router.bias[0] = 10.0
        ids = moe.experts  # the offsets this routing produces
        offsets = ids.row_offsets(torch.zeros(TOKENS * TOP_K, dtype=torch.int64))
        self.assertEqual(offsets.tolist(), [0] + [TOKENS * TOP_K] * E)
        want = reference_moe(x, moe.router.weight.detach(), moe.router.bias.detach(), gu, dn)
        torch.testing.assert_close(moe(x, allow_oracle=True).float(), want, rtol=1e-4, atol=1e-4)


class GptOssLayoutTest(unittest.TestCase):
    """The CPU-catchable layout traps: the de-interleave, the block form, the kernel's axes."""

    def test_the_deinterleave_puts_even_rows_first_then_odd(self):
        t = torch.arange(2 * 3 * 2, dtype=torch.uint8).reshape(1, 6, 2)
        got = deinterleave_gate_up(t)
        self.assertEqual(got[0, :, 0].tolist(), [0, 4, 8, 2, 6, 10])
        self.assertEqual(deinterleave_gate_up(torch.zeros(2, 4)).shape, (2, 4))
        with self.assertRaises(ValueError):
            deinterleave_gate_up(torch.zeros(1, 5, 2))

    def test_the_four_dimensional_block_form_flattens_to_the_kernels_two_per_byte(self):
        blocks = torch.randint(0, 256, (2, 3, 4, 16), dtype=torch.uint8)
        flat = flatten_mxfp4_blocks(blocks)
        self.assertEqual(flat.shape, (2, 3, 64))                 # K/2 = 4 groups x 16 bytes
        torch.testing.assert_close(flat, blocks.reshape(2, 3, 64))
        torch.testing.assert_close(flatten_mxfp4_blocks(flat), flat)   # the flat form passes through
        with self.assertRaises(ValueError):                      # 8 bytes is not a 32-value group
            flatten_mxfp4_blocks(torch.zeros(2, 3, 4, 8, dtype=torch.uint8))
        with self.assertRaises(ValueError):                      # bf16 is not a packed payload
            flatten_mxfp4_blocks(torch.zeros(2, 3, 64))

    def test_the_load_transform_hands_the_kernel_the_axes_it_reads(self):
        blocks, scales, bias = mxfp4_stack(2 * INTER, HIDDEN, seed=3)
        packed, scales_sm90, out_bias = load_expert_stack(
            blocks, scales, bias, interleaved_gate_up=True)
        n_pad, k_pad = moe_gemm.pad128(2 * INTER), moe_gemm.pad128(HIDDEN)   # padded to 128
        self.assertEqual(packed.shape, (E, n_pad, k_pad // 2))
        self.assertEqual(scales_sm90.shape, (E, n_pad // 64, k_pad // 128, 256))  # fold blocks
        self.assertEqual(scales_sm90.dtype, torch.uint8)                    # raw E8M0, not converted
        self.assertTrue(scales_sm90.is_contiguous())
        # Unfolded, the kernel's scales are exactly the de-interleaved scales, plus padding.
        unfolded = moe_gemm.unfold_mxfp4_scales_for_sm90(scales_sm90)
        torch.testing.assert_close(unfolded[:, :2 * INTER, :HIDDEN // 32],
                                   deinterleave_gate_up(scales))
        torch.testing.assert_close(out_bias, deinterleave_gate_up(bias))

    def test_mismatched_blocks_scales_and_bias_refuse_to_load(self):
        blocks, scales, bias = mxfp4_stack(2 * INTER, HIDDEN, seed=4)
        with self.assertRaises(ValueError):                 # scales say a different K
            load_expert_stack(blocks, scales[:, :, :1], bias, interleaved_gate_up=True)
        with self.assertRaises(ValueError):                 # bias is not [E, N]
            load_expert_stack(blocks, scales, bias[:, :4], interleaved_gate_up=True)
        with self.assertRaises(ValueError):                 # a converted scale, not the raw byte
            load_expert_stack(blocks, scales.float(), bias, interleaved_gate_up=True)

    def test_the_offsets_are_device_side_int64_and_cover_every_row(self):
        experts = GptOssMxFp4Experts(num_experts=E, hidden_size=HIDDEN, intermediate_size=INTER)
        flat = torch.tensor([3, 0, 0, 2, 3, 0], dtype=torch.int64)
        offsets = experts.row_offsets(flat)
        self.assertEqual(offsets.dtype, torch.int64)
        self.assertEqual(offsets.tolist(), [0, 3, 3, 4, 6])     # expert 1 owns no rows
        self.assertEqual(int(offsets[-1]), flat.numel())


class GptOssRouterAndActivationTest(unittest.TestCase):
    """The router's order and the activation's one-sided clamp."""

    def test_the_router_softmaxes_over_the_selected_experts_only(self):
        # Four competitive experts, the case where the two orders diverge most.
        logits = torch.tensor([[4.0, 3.9, 3.8, 3.7]])
        weights, ids = route_top_k(logits, 2)
        self.assertEqual(ids.tolist(), [[0, 1]])
        torch.testing.assert_close(weights.sum(-1), torch.ones(1))
        torch.testing.assert_close(weights, torch.softmax(torch.tensor([[4.0, 3.9]]), dim=-1))
        # Softmax over all four and then top-2 leaves the other two experts' mass behind: it sums
        # to 0.5498, not 1, so every token's FFN output would be scaled down by nearly half.
        other = torch.topk(torch.softmax(logits, dim=-1), 2, dim=-1).values
        self.assertAlmostEqual(float(other.sum()), 0.5498, places=4)
        self.assertFalse(torch.allclose(weights, other))

    def test_the_swiglu_clamps_gate_above_only_and_adds_one_to_up(self):
        gate_up = torch.tensor([[9.0, -9.0], [-9.0, 9.0]])      # halves: gate then up
        got = clamped_swiglu(gate_up, LIMIT)
        gate = torch.tensor([7.0, -9.0])                        # clamped above, NOT below
        up = torch.tensor([-7.0, 7.0])                          # clamped both ways
        torch.testing.assert_close(got.reshape(-1), gate * torch.sigmoid(gate * SWIGLU_ALPHA) * (up + 1.0))

    def test_a_block_without_weights_or_with_a_cuda_free_oracle_refuses(self):
        experts = GptOssMxFp4Experts(num_experts=E, hidden_size=HIDDEN, intermediate_size=INTER)
        with self.assertRaises(RuntimeError):
            experts(torch.randn(2, HIDDEN), torch.zeros(2, TOP_K, dtype=torch.int64),
                    torch.ones(2, TOP_K), allow_oracle=True)
        moe, _, _ = built_block()
        with self.assertRaises(RuntimeError):                   # the oracle is opt-in
            moe(torch.randn(2, HIDDEN))
        with self.assertRaises(ValueError):                     # wrong hidden size
            moe.experts(torch.randn(2, HIDDEN + 1), torch.zeros(2, TOP_K, dtype=torch.int64),
                        torch.ones(2, TOP_K), allow_oracle=True)

    def test_a_gpu_without_the_kernel_names_the_fix_that_applies_to_it(self):
        """an H100 needs a build with -DTND_ENABLE_FP8_GEMM=ON; any other GPU never runs it."""
        x = unittest.mock.MagicMock(is_cuda=True, device=torch.device("cuda", 0))
        for cap, want, not_want in (((9, 0), "-DTND_ENABLE_FP8_GEMM=ON", "this GPU is"),
                                    ((8, 0), "this GPU is sm_80", "CMAKE_ARGS"),
                                    ((10, 0), "this GPU is sm_100", "CMAKE_ARGS")):
            with unittest.mock.patch.object(gpt_oss, "kernel_available", return_value=False), \
                 unittest.mock.patch.object(torch.cuda, "get_device_capability", return_value=cap):
                with self.assertRaises(RuntimeError) as raised:
                    gpt_oss.grouped_experts(x, None, None, None, 0, allow_oracle=False)
            self.assertIn(want, str(raised.exception))
            self.assertNotIn(not_want, str(raised.exception))

    def test_the_sm90_kernel_is_absent_here_so_the_oracle_is_what_ran(self):
        """Pins why this suite is CPU-honest: the op is not in a CPU build."""
        self.assertFalse(moe_gemm.available() and torch.cuda.is_available()
                         and torch.cuda.get_device_capability()[0] == 9)


class _TwoLayerModel(torch.nn.Module):
    """The smallest tree the residency scans: two `GptOssMoE` modules at `layers.N.mlp`."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([
            torch.nn.ModuleDict({"mlp": GptOssMoE(config())}) for _ in range(2)])


def checkpoint_tensors(prefix: str, seed: int) -> dict[str, torch.Tensor]:
    """One layer's six expert tensors under gpt-oss's own names."""
    gu = mxfp4_stack(2 * INTER, HIDDEN, seed)
    dn = mxfp4_stack(HIDDEN, INTER, seed + 1)
    by_role = dict(gate_up_blocks=gu[0], gate_up_scales=gu[1], gate_up_bias=gu[2],
                   down_blocks=dn[0], down_scales=dn[1], down_bias=dn[2])
    return {prefix + EXPERT_SUFFIXES[role]: t for role, t in by_role.items()}


class GptOssResidencyTest(unittest.TestCase):
    """The loader-facing half: checkpoint tensors in, loaded packed stacks out."""

    def setUp(self):
        torch.manual_seed(11)
        self.model = _TwoLayerModel()
        self.res = GptOssMxFp4Residency(self.model, device="cpu")
        self.prefixes = ["model.layers.0.mlp.", "model.layers.1.mlp."]

    def test_it_claims_exactly_the_six_expert_tensors_of_every_layer(self):
        wanted = self.res.wanted_keys()
        self.assertEqual(len(wanted), 6 * 2)
        for p in self.prefixes:
            self.assertIn(p + "experts.gate_up_proj_blocks", wanted)
            self.assertIn(p + "experts.down_proj_scales", wanted)
        # The router is NOT claimed: it is an ordinary Parameter on the loader's 1:1 path.
        self.assertNotIn("model.layers.0.mlp.router.weight", wanted)
        self.assertIsNone(self.res.slot_for("model.layers.0.mlp.router.weight"))

    def test_a_layer_loads_as_soon_as_its_six_arrive_in_any_order(self):
        """The case the change makes true, and the memory property: the stash empties per layer."""
        tensors = {}
        for p, seed in zip(self.prefixes, (21, 41)):
            tensors.update(checkpoint_tensors(p, seed))
        completed = [k for k in sorted(tensors) if self.res.fill(k, tensors[k])]
        self.assertEqual(len(completed), 2, "each layer completes exactly once")
        self.res.finalize()
        self.assertEqual(self.res.loaded, set(self.prefixes))
        self.assertTrue(all(not s for s in self.res._stash.values()), "raw tensors were not freed")

        # The stacks equal a direct load of the same checkpoint tensors.
        want = GptOssMxFp4Experts(num_experts=E, hidden_size=HIDDEN, intermediate_size=INTER)
        first = checkpoint_tensors(self.prefixes[0], 21)
        want.load(**{role: first[self.prefixes[0] + suf] for role, suf in EXPERT_SUFFIXES.items()})
        got = self.model.layers[0]["mlp"].experts
        torch.testing.assert_close(got.gate_up_blocks, want.gate_up_blocks)
        torch.testing.assert_close(got.gate_up_scales, want.gate_up_scales)
        torch.testing.assert_close(got.down_bias, want.down_bias)

    def test_an_incomplete_layer_refuses_to_serve(self):
        """Boundary: five of six tensors is a stack with uninitialised weights, so finalize fails."""
        full = checkpoint_tensors(self.prefixes[0], 21)
        full.update(checkpoint_tensors(self.prefixes[1], 41))
        dropped = self.prefixes[1] + EXPERT_SUFFIXES["down_scales"]
        for k, t in full.items():
            if k != dropped:
                self.res.fill(k, t)
        with self.assertRaises(RuntimeError) as cm:
            self.res.finalize()
        msg = str(cm.exception)
        self.assertIn(dropped, msg)
        self.assertIn("1 of 2", msg)

    def test_an_unknown_or_repeated_tensor_is_refused_not_dropped(self):
        tensors = checkpoint_tensors(self.prefixes[0], 21)
        key = self.prefixes[0] + EXPERT_SUFFIXES["gate_up_blocks"]
        with self.assertRaises(KeyError):                       # not an expert tensor
            self.res.fill(self.prefixes[0] + "experts.gate_up_proj", tensors[key])
        with self.assertRaises(KeyError):                       # no such layer
            self.res.fill("model.layers.9.mlp." + EXPERT_SUFFIXES["down_bias"], tensors[key])
        self.res.fill(key, tensors[key])
        with self.assertRaises(RuntimeError):                   # handed over twice
            self.res.fill(key, tensors[key])

    def test_a_model_with_no_moe_module_refuses_the_residency(self):
        with self.assertRaises(ValueError):
            GptOssMxFp4Residency(torch.nn.Linear(4, 4))


if __name__ == "__main__":
    unittest.main()
