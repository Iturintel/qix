"""DeepSeek-V4's routed experts over FlashInfer's MoE all-to-all, on 2+ NVIDIA GPUs.

`V4MoE._forward_a2a` (TND_EP_A2A=flashinfer) sends each token once to each rank
that owns one of its experts, runs only the local experts there
(`V4StackedExperts.forward_fi_local`) and combines the shares back. Each rank
here holds E/N experts sliced from one seeded full set, and compares its routed
output with the full set run on its own GPU through the same fused kernel
(`_forward_fi`): same weights, same MXFP8 activations, so the only difference is
the order of the per-rank sums.

On a GPU outside the sm_100 family (sm_120: RTX PRO 6000, RTX 50-series) the stacks
keep the checkpoint's "halves" layout and BF16 travels (`V4MoE._forward_a2a_bf16`);
the reference is then the stacks' own one-GPU forward (`V4StackedExperts.forward`).

Cases, every rank at once: uneven token counts per rank under one agreed row
bound; a rank that sends nothing (a dummy forward) while the other sends; and
the bound at its maximum.

    python3 -m pytest tests/test_v4_ep_a2a_gpu.py -v
"""
from __future__ import annotations

import json
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

E, K, D, I = 16, 4, 1024, 512         # toy V4: 16 experts, top-4, FlashInfer-legal sizes
ROWS = 64                             # the agreed per-rank bound (the convoy's T_group)
REL = 2e-2                            # the fused MXFP8 arms: the input is quantised too
# The BF16 arm against the one-GPU forward: only the BF16 rounding of each rank's share and
# of the combine (2^-9 each). Measured 2.31e-3 to 2.42e-3 on 2x RTX PRO 6000 (2026-12-04).
REL_BF16 = 4e-3
# Share of output values whose BF16 rounding equals the one-GPU forward's: 63.3 % to 70.3 %
# over the 5 non-empty cases of the two runs on 2x RTX PRO 6000 (2026-12-04, identical).
# A share below 55 % means more than the two roundings moved the values.
BF16_EQUAL_MIN = 0.55


def _have():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False, "needs 2 CUDA GPUs"
    from tnd.kernels import sm100_family
    if not sm100_family(0):
        # not "major >= 10": an sm_120 GPU has neither fused kernel (2x RTX PRO 6000, 2026-12-04:
        # "No supported CUDA architectures found for major versions [10]")
        return False, "needs the sm_100 family (the CuTe DSL MXFP8 x MXFP4 MoE, the trtllm MoE)"
    try:
        from flashinfer.comm import MoeAlltoAll  # noqa: F401
        from flashinfer.fused_moe import cute_dsl_fused_moe_mxfp8_mxfp4  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return False, f"FlashInfer without MoeAlltoAll / the fused MoE: {exc}"
    return True, ""


_OK, _SKIP = _have()


def _have_bf16_route():
    """2 GPUs outside the sm_100 family (sm_120, Hopper and older) with FlashInfer's
    `MoeAlltoAll`: the case of the BF16 arm with the halves layout."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False, "needs 2 CUDA GPUs"
    from tnd.kernels import sm100_family
    if sm100_family(0):
        return False, "the sm_100 family serves the fused layouts (the tests above)"
    try:
        from flashinfer.comm import MoeAlltoAll  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return False, f"FlashInfer without MoeAlltoAll: {exc}"
    return True, ""


_BF16_OK, _BF16_SKIP = _have_bf16_route()


def _full_experts(dev, layout):
    from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
    se = V4StackedExperts(E, D, I, swiglu_limit=10.0, layout=layout).to(dev)
    g = torch.Generator(device=dev).manual_seed(7)
    with torch.no_grad():
        for name in ("w13_packed", "w2_packed"):
            b = getattr(se, name)
            b.copy_(torch.randint(0, 256, b.shape, dtype=torch.uint8, device=dev, generator=g))
        for name in ("w13_scale", "w2_scale"):
            b = getattr(se, name)
            b.copy_(torch.randint(122, 130, b.shape, dtype=torch.uint8, device=dev, generator=g))
    return se


def _local_experts(full, off, n, dev, layout):
    from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts
    se = V4StackedExperts(n, D, I, swiglu_limit=10.0, layout=layout).to(dev)
    with torch.no_grad():
        for name in ("w13_packed", "w2_packed", "w13_scale", "w2_scale"):
            getattr(se, name).copy_(getattr(full, name)[off:off + n])
    return se


def _routing(n, rank, dev):
    g = torch.Generator(device=dev).manual_seed(100 + rank)
    x = (torch.randn(n, D, device=dev, generator=g) * 0.5).to(torch.bfloat16)
    s = torch.rand(n, E, device=dev, generator=g)
    w, ids = s.topk(K, dim=-1)
    return x, ids.to(torch.int32), (w / w.sum(-1, keepdim=True)).float()


def _rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def _worker(rank, world, out_dir, layout="interleave64"):
    from test_ep_row_exchange_gpu import _rank_env
    _rank_env(rank, world)
    os.environ.update(TND_EP_WORLD_SIZE=str(world), TND_EP_RANK=str(rank),
                      TND_EP_A2A="flashinfer")
    dev = torch.device("cuda", rank)
    from tnd._ep_runner import make_moe_a2a
    from tnd.models.deepseek_v4_moe import V4MoE
    moe = V4MoE(layer_id=5, dim=D, moe_inter_dim=I, n_routed_experts=E, n_activated_experts=K,
                vocab_size=32, num_hash_layers=0, dtype=torch.bfloat16, packed_experts=True,
                stacked_experts=True)
    full = _full_experts(dev, layout)
    moe.experts_stacked = _local_experts(full, moe.ep_expert_offset, moe.n_routed_local, dev,
                                         layout)
    ref = {"trtllm": full._forward_trtllm, "halves": full.forward}.get(layout, full._forward_fi)
    moe.attach_ep_dispatcher(object())
    moe._ep_a2a = make_moe_a2a(world, rank, E, K, D, ROWS)
    moe._ep_pad_rows = ROWS
    rep = {"rank": rank, "cases": {}}
    cases = {
        "uneven": [37, 20, 5, 64][:world],
        "one_rank_idle": [24] + [0] * (world - 1),
        "at_the_bound": [ROWS] * world,
    }
    for name, counts in cases.items():
        n = counts[rank]
        x, ids, w = _routing(n, rank, dev)
        with torch.no_grad():
            got = moe._forward_a2a(moe._ep_a2a, x, ids, w)
            want = ref(x, ids, w) if n else torch.zeros(0, D, device=dev)
        torch.cuda.synchronize()
        rep["cases"][name] = {"n": n, "shape": list(got.shape),
                              "rel": _rel(got, want) if n else 0.0,
                              "finite": bool(torch.isfinite(got).all()),
                              "bf16_equal": (float((got.bfloat16() == want.bfloat16()).float().mean())
                                             if n else 1.0)}
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(rep, f)


@unittest.skipUnless(_OK, _SKIP)
class V4ExpertsOverFlashInferA2A(unittest.TestCase):

    def _check(self, world, layout="interleave64"):
        from test_ep_row_exchange_gpu import _spawn
        reports = _spawn(self, _worker, world, layout)
        self.assertEqual(world, len(reports))
        for r in reports:
            for name, c in r["cases"].items():
                tag = f"rank {r['rank']} {name}"
                print(f"{layout} world {world} {tag}: {c}")
                self.assertEqual([c["n"], D], c["shape"], tag)
                self.assertTrue(c["finite"], tag)
                if layout == "halves":
                    self.assertLess(c["rel"], REL_BF16, f"{tag}: {c}")
                    if c["n"]:
                        self.assertGreater(c["bf16_equal"], BF16_EQUAL_MIN, f"{tag}: {c}")
                else:
                    self.assertLess(c["rel"], REL, f"{tag}: {c}")

    def test_two_gpus(self):
        self._check(2)

    def test_four_gpus(self):
        if torch.cuda.device_count() < 4:
            self.skipTest("needs 4 GPUs")
        self._check(4)

    def test_two_gpus_trtllm_layout(self):
        """TND_V4_MOE_KERNEL=trtllm stores the experts in TRT-LLM's layout; the
        local experts then run `trtllm_fp4_block_scale_routed_moe` with this
        rank's offset. Reference: the full set through `_forward_trtllm`."""
        self._check(2, "trtllm")


@unittest.skipUnless(_BF16_OK, _BF16_SKIP)
class V4ExpertsOverFlashInferA2ABf16(unittest.TestCase):
    """sm_120: the halves layout, BF16 on the wire, the stacks' own forward (the tile
    or the pair-GEMV) on LOCAL ids. Reference: the full set through the same forward."""

    _check = V4ExpertsOverFlashInferA2A._check

    def test_two_gpus(self):
        self._check(2, "halves")

    def test_four_gpus(self):
        if torch.cuda.device_count() < 4:
            self.skipTest("needs 4 GPUs")
        self._check(4, "halves")


if __name__ == "__main__":
    unittest.main()
