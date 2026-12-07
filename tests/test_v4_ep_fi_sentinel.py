"""The FlashInfer route learns the dispatcher's padding sentinel (CPU-only).

The first hardware run of DeepSeek-V4-Flash under expert parallelism
(2026-09-21, 8xH200, `runs/deepseek-ai_DeepSeek-V4-Flash/tnd/1790015053.log`)
failed every CUDA-graph capture on every rank:

    tnd_ep.ep_dispatch LIVE - first invocation
    TMA Desc ... gmem_address 0 ... Error: Failed to initialize the TMA descriptor 1
    v1 CUDA graph capture failed for bucket=512 (CUDA error: unspecified launch failure)

Two defects composed. `V4MoE._forward_ep` hands the grouped kernel the
dispatcher's PACKET, whose padding rows carry expert id = slab capacity
(49,152). Every TND grouped kernel treats an id >= E as a drop; FlashInfer's
fused MoE does not, and indexed a weight slab at expert 49,152. And
`prepare_for_graph_capture` warmed FlashInfer at `(bucket, top_k)` -- the
non-EP shape -- so the EP packet shape `(world * bucket, 1)` met its JIT and
autotune INSIDE the capture.

Both fixes are pure functions, tested here without a GPU:
`fi_mask_sentinel` folds the sentinel before the kernel sees it, and
`fi_warm_shapes` names every shape the kernel will meet inside a capture.
The `_forward_fi` call site is pinned by source order, the way
`tests/test_ep_serve_flag.py` pins the env-before-reexec ordering.
"""
from __future__ import annotations

import inspect
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

from tnd.models.deepseek_v4_stacked_experts import (  # noqa: E402
    V4StackedExperts, fi_mask_sentinel,
)
from tnd.models.deepseek_v4_runner import fi_warm_shapes  # noqa: E402


# ----------------------------------------------------------------------
# fi_mask_sentinel
# ----------------------------------------------------------------------
class TestSentinelFold:
    def test_the_dispatcher_sentinel_folds_to_expert_zero_at_weight_zero(self):
        # A V4-Flash rank: 32 local experts, slab capacity 49,152 as the sentinel.
        ids = torch.tensor([[3], [49152], [31], [49152]], dtype=torch.int32)
        wts = torch.tensor([[1.0], [1.0], [1.0], [1.0]], dtype=torch.float32)
        out_ids, out_w = fi_mask_sentinel(ids, wts, n_experts=32)
        assert out_ids.tolist() == [[3], [0], [31], [0]]
        assert out_w.tolist() == [[1.0], [0.0], [1.0], [0.0]]

    def test_both_ends_of_the_range_fold(self):
        # docs/models/ARCHITECTURE.md: a one-sided guard let -1 index one
        # element before the table. Close both ends.
        ids = torch.tensor([[-1, 0, 7, 8]], dtype=torch.int32)
        wts = torch.full((1, 4), 0.25)
        out_ids, out_w = fi_mask_sentinel(ids, wts, n_experts=8)
        assert out_ids.tolist() == [[0, 0, 7, 0]]
        assert out_w.tolist() == [[0.0, 0.25, 0.25, 0.0]]

    def test_live_rows_pass_through_untouched(self):
        ids = torch.randint(0, 32, (64, 6), dtype=torch.int32)
        wts = torch.rand(64, 6)
        out_ids, out_w = fi_mask_sentinel(ids, wts, n_experts=32)
        assert torch.equal(out_ids, ids)
        assert torch.equal(out_w, wts)

    def test_dtypes_and_shapes_are_preserved(self):
        # `_forward_fi` passes int32 ids and fp32 weights; the fold must hand
        # back exactly that, or the kernel call after it changes contract.
        ids = torch.tensor([[49152]], dtype=torch.int32)
        wts = torch.tensor([[1.0]], dtype=torch.float32)
        out_ids, out_w = fi_mask_sentinel(ids, wts, n_experts=32)
        assert out_ids.dtype == torch.int32 and out_w.dtype == torch.float32
        assert out_ids.shape == ids.shape and out_w.shape == wts.shape

    def test_forward_fi_folds_before_it_launches(self):
        # Source-order pin: the fold must sit between the id/weight casts and
        # the kernel launch, and it is the FOLDED tensors that get made
        # contiguous and launched. There is no value to assert on without a GPU.
        src = inspect.getsource(V4StackedExperts._forward_fi)
        fold = src.index("ids, wts = fi_mask_sentinel(ids, wts, self.n_experts)")
        contig = src.index("ids = ids.contiguous()")
        launch = src.index("cute_dsl_fused_moe_mxfp8_mxfp4(")
        wrapper = src.index("_fi_wrapper(")
        assert fold < contig < launch, "fold, then contiguous, then launch"
        assert fold < wrapper, "the opt-in wrapper entry point must see folded ids too"


# ----------------------------------------------------------------------
# fi_warm_shapes
# ----------------------------------------------------------------------
class TestWarmShapes:
    def test_non_ep_is_bucket_rows_of_top_k(self):
        assert fi_warm_shapes([1, 16, 512], top_k=6, spec_active=False, ep_world=1, max_tokens=8192) == [
            (1, 6), (16, 6), (512, 6)]

    def test_speculation_doubles_the_tokens(self):
        got = fi_warm_shapes([16], top_k=6, spec_active=True, ep_world=1, max_tokens=8192)
        assert got == [(16, 6), (32, 6)]

    def test_ep_adds_the_packet_shape_world_x_tokens_x_top_k_rows(self):
        # The packet is world * M rows with M = T * top_k (ep_dispatcher.cpp:289,334):
        # V4-Flash on 8 H200, bucket 16 -> 768 rows, bucket 512 -> 24,576 rows, S=1.
        # Until 2026-09-27 this warmed (128, 1) and (4096, 1) -- top_k times too few
        # rows -- and the real shape was first met inside the decode capture.
        got = fi_warm_shapes([16, 512], top_k=6, spec_active=False, ep_world=8, max_tokens=8192,
                             bounded=False)
        assert (768, 1) in got and (24576, 1) in got, got
        assert (128, 1) not in got and (4096, 1) not in got
        # The non-EP shapes stay: prefill and the eager fallback still use them.
        assert (16, 6) in got and (512, 6) in got

    def test_a_dispatcher_at_world_one_warms_the_packet_too(self):
        # TND_EP_WORLD_SIZE=1 wires the dispatcher and the same packet path
        # (the local-permute degenerate case); its shapes were never warmed.
        got = fi_warm_shapes([128], top_k=6, spec_active=False, ep_world=1, max_tokens=8192,
                             ep_attached=True)
        assert (768, 1) in got and (128, 6) in got
        assert (768, 1) not in fi_warm_shapes([128], top_k=6, spec_active=False, ep_world=1,
                                              max_tokens=8192, ep_attached=False)

    def test_ep_with_speculation_warms_the_doubled_packet_too(self):
        got = fi_warm_shapes([512], top_k=6, spec_active=True, ep_world=8, max_tokens=8192,
                             bounded=False)
        assert (49152, 1) in got

    def test_a_packet_wider_than_the_wrapper_workspace_is_refused_only_when_bounded(self):
        with pytest.raises(ValueError, match="TND_V4_MOE_FI_MAX_TOKENS"):
            fi_warm_shapes([512], top_k=6, spec_active=False, ep_world=8, max_tokens=8192,
                           bounded=True)
        got = fi_warm_shapes([512], top_k=6, spec_active=False, ep_world=8, max_tokens=8192,
                             bounded=False)
        assert (24576, 1) in got

    def test_a_packet_too_wide_only_because_of_mtp_pairs_names_mtp(self):
        # Item 10 of the last E3b piece of under MTP every
        # decode row is a pair, so bucket 128 at EP2 packs 2 x 256 x 6 = 3,072 rows; with
        # a wrapper bound of 2,048 only the doubled bucket is too wide, and the refusal
        # says so. MTP off, the same bucket fits (1,536 rows) and names the bucket as before.
        with pytest.raises(ValueError, match=r"bucket 128 doubled by MTP's verify rows"):
            fi_warm_shapes([128], top_k=6, spec_active=True, ep_world=2, max_tokens=2048)
        assert (1536, 1) in fi_warm_shapes([128], top_k=6, spec_active=False, ep_world=2,
                                           max_tokens=2048)
        with pytest.raises(ValueError, match=r"ep_world=2 x bucket 256 x top_k=6"):
            fi_warm_shapes([256], top_k=6, spec_active=False, ep_world=2, max_tokens=2048)

    def test_sorted_and_deduplicated(self):
        got = fi_warm_shapes([16, 16, 8], top_k=6, spec_active=True, ep_world=2, max_tokens=8192,
                             bounded=False)
        assert got == sorted(set(got))

