"""The EP decode step's three per-step costs.

4x B300 EP4, DeepSeek-V4-Flash, lg4 c128: TND 11,074 gen tok/s against tuned SGLang's 11,588.
CPU only, no GPU, no DeepGEMM (a stand-in module gives Mega MoE's buffers their sizes):

1. Bucket padding. The convoy rounds every rank's decode rows up to the bucket of the widest
   rank. With power-of-two buckets one rank at 33 rows sent all four to 64. The runner now
   captures 1, 2, 4, 8, 12, then every 8 rows to 128 (`decode_graph_buckets`; on one GPU,
   replicas and TP too, where a 33-row step no longer replays 64 rows), and the convoy rounds
   to the buckets every family captured on every rank (`convoy_bucket_export`,
   `agree_buckets`).
2. Mega MoE's size. Under EP a decode step ran the 17,280-token Mega MoE instance. A forward whose
   group-agreed rows fit the decode bound now runs a decode-sized buffer (`MegaFFNContext`), and
   every rank picks the same buffer for the same forward.
3. Ops outside the graph. Under the EP layout the eager step's int inputs ride one pinned copy
   (`TND_RUNNER_PACKED_INPUTS`): one upload and three device ops, counted here.

    python -m pytest tests/test_v4_ep_decode_step.py -q
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from tnd import cuda_graph as cg  # noqa: E402

SGLANG_128 = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128)


def _fake_exchange(*per_rank):
    """An `_ep_load_agree` exchange: rank r's tensor is ``per_rank[r]`` (this rank is 0)."""
    def exchange(t):
        rows = [t.tolist()] + [list(map(int, p(t))) for p in per_rank]
        return torch.tensor(rows, dtype=torch.int32)
    return exchange


class BucketLadderTest(unittest.TestCase):
    def test_33_rows_on_one_rank_pick_a_bucket_of_at_most_40(self):
        """Arm H's wave 2 (T_r 32/33/32/31): the runner captures 40 under the convoy, and the
        list the convoy rounds to keeps it when every family and every rank captured it."""
        env = {"TND_EP_WORLD_SIZE": "4"}
        self.assertTrue(cg.convoy_attached(env))
        buckets, why = cg.decode_graph_buckets(128, cg.convoy_attached(env), env, lane_families=7)
        self.assertEqual(buckets, SGLANG_128)
        self.assertEqual(min(b for b in buckets if b >= 33), 40)
        self.assertIn("12.43", why)
        self.assertIn("+12 buckets x 8 graph families", why)
        # the export: the model runner's family and V4's lane widths, intersected
        lanes = [list(buckets)] * 7
        value = cg.convoy_bucket_export([list(buckets)] + lanes, 128)
        self.assertEqual(value, ",".join(map(str, SGLANG_128)))
        # a lane that lost 40 at load drops it from the list: T_group then rounds to 48, a
        # bucket every family replays, never to an eager step at 40 rows
        holed = [b for b in buckets if b != 40]
        held = [int(v) for v in cg.convoy_bucket_export([list(buckets), holed], 128).split(",")]
        self.assertEqual(min(b for b in held if b >= 33), 48)
        # and across ranks: the buckets every rank holds
        from tnd import _ep_load_agree as la
        ex = _fake_exchange(lambda t: t.tolist(),
                            lambda t: [0 if i == 39 else int(v) for i, v in enumerate(t.tolist())])
        agreed = la.agree_buckets(ex, list(buckets), "cpu")
        self.assertNotIn(40, agreed)
        self.assertIn(48, agreed)

    def test_one_gpu_top_48_holds_40_and_48(self):
        buckets, why = cg.decode_graph_buckets(48, False, {})
        self.assertEqual(buckets, (1, 2, 4, 8, 12, 16, 24, 32, 40, 48))
        self.assertIn(40, buckets)
        self.assertIn(48, buckets)
        self.assertIn("UNMEASURED", why)

    def test_boundaries_one_gpu_top_and_the_operator_list(self):
        # one GPU and a world of 1 get the same ladder as the convoy (every 8 rows): a 33-row
        # step no longer replays the 64-row graph
        self.assertFalse(cg.convoy_attached({"TND_EP_WORLD_SIZE": "1"}))
        self.assertTrue(cg.convoy_attached({"TND_EP_WORLD_SIZE": "1", "TND_EP_WORLD1": "1"}))
        self.assertEqual(cg.decode_graph_buckets(128, False, {})[0], SGLANG_128)
        # a top between rungs is its own rung; the rungs above it go
        b100 = cg.decode_graph_buckets(100, True, {})[0]
        self.assertEqual(b100[-2:], (96, 100))
        self.assertEqual(cg.decode_graph_buckets(8, True, {})[0], (1, 2, 4, 8))
        # above 128 the ladder stops at 128 and the top is added (unchanged rule)
        self.assertEqual(cg.decode_graph_buckets(256, True, {})[0][-2:], (128, 256))
        # the operator's list (the A/B) wins under the convoy, and is ignored without it
        env = {"TND_EP_CONVOY_BUCKETS": "1,2,4,8,16,32,64,128"}
        pow2, why = cg.decode_graph_buckets(128, True, env)
        self.assertEqual(pow2, cg._DEFAULT_BUCKETS)
        self.assertIn("operator-set", why)
        self.assertEqual(cg.decode_graph_buckets(128, False, env)[0], SGLANG_128)
        with self.assertRaises(ValueError):
            cg.decode_graph_buckets(128, True, {"TND_EP_CONVOY_BUCKETS": "1,0"})
        # the cap: nothing above max_num_seqs reaches the convoy
        self.assertEqual(cg.convoy_bucket_export([[1, 2, 40, 128]], 64), "1,2,40")
        self.assertEqual(cg.convoy_bucket_export([], 64), "")


def _fake_deep_gemm():
    """A `deep_gemm` with the two calls `MegaFFNContext` makes: a buffer that reports DeepGEMM's
    token alignment (960 here) and a block size."""
    dg = types.ModuleType("deep_gemm")
    calls = []

    def get_symm_buffer_for_mega_moe(group, n_experts, rows, topk, dim, inter, **_kw):
        calls.append(int(rows))
        aligned = -(-int(rows) // 960) * 960
        return types.SimpleNamespace(num_max_tokens_per_rank=aligned,
                                     buffer=torch.zeros(4096, dtype=torch.int8))
    dg.get_symm_buffer_for_mega_moe = get_symm_buffer_for_mega_moe
    dg.get_block_m_for_mega_moe = lambda *a: 64
    dg.calls = calls
    return dg


def _ep_ctx(env: dict, world: int = 4):
    from tnd.models import deepseek_v4_mega as mg
    layer = types.SimpleNamespace(n_local=64, topk=6, dim=4096, inter=2048)
    dg = _fake_deep_gemm()
    with mock.patch.dict(sys.modules, {"deep_gemm": dg}), mock.patch.dict(os.environ, env):
        ctx = mg.MegaFFNContext(types.SimpleNamespace(), [layer], world, 0, 128, 16512,
                                group=object())
    return ctx, dg


def _layer(pad):
    from tnd.models import deepseek_v4_mega as mg
    lay = mg.MegaLayer.__new__(mg.MegaLayer)
    lay.owner = types.SimpleNamespace(_ep_pad_rows=pad)
    return lay


class MegaDecodeBufferTest(unittest.TestCase):
    def test_ep_decode_step_uses_the_decode_sized_instance(self):
        ctx, dg = _ep_ctx({})
        self.assertEqual(dg.calls, [128, 16512])          # D first: every rank in this order
        self.assertIsNot(ctx.D, ctx.P)
        self.assertLess(ctx.D.max_tokens, ctx.P.max_tokens)
        self.assertEqual((ctx.D.max_tokens, ctx.P.max_tokens), (960, 17280))
        # a decode-only convoy step: 32 rows per rank, no pad set -> D on every rank
        self.assertIs(ctx.buffer_for("decode", _layer(None)._pad(32)), ctx.D)
        # the 1-token forward of a prompt step (pad 128): the real rows and a peer's dummy
        self.assertIs(ctx.buffer_for("decode", _layer(128)._pad(12)), ctx.D)
        self.assertIs(ctx.buffer_for("decode", _layer(128)._pad(0)), ctx.D)
        # a multi-token forward at T_pad 2,048: a prompt row on the prefill loop, a context
        # band on the decode loop and a dummy all take P -- the side does not decide
        self.assertIs(ctx.buffer_for("prefill", _layer(2048)._pad(300)), ctx.P)
        self.assertIs(ctx.buffer_for("decode", _layer(2048)._pad(700)), ctx.P)
        self.assertIs(ctx.buffer_for("decode", _layer(2048)._pad(0)), ctx.P)
        # the bound itself is D; one past it is P
        self.assertIs(ctx.buffer_for("decode", 128), ctx.D)
        self.assertIs(ctx.buffer_for("decode", 129), ctx.P)
        # the warm-ups name their buffer outright
        with ctx.using(ctx.P):
            self.assertIs(ctx.buffer_for("decode", 1), ctx.P)
        self.assertEqual(ctx.buffers(), [ctx.D, ctx.P])

    def test_ab_switch_and_one_gpu_keep_their_buffers(self):
        ctx, dg = _ep_ctx({"TND_V4_MEGA_EP_DECODE_BUFFER": "0"})
        self.assertEqual(dg.calls, [16512])
        self.assertIs(ctx.D, ctx.P)
        self.assertIs(ctx.buffer_for("decode", 32), ctx.D)
        self.assertEqual(ctx.buffers(), [ctx.D])
        # one GPU: by side, as before (two buffers for the overlap split's two streams)
        one, _ = _ep_ctx({}, world=1)
        self.assertTrue(one.split)
        self.assertIs(one.buffer_for("decode", 16000), one.D)
        self.assertIs(one.buffer_for("prefill", 3), one.P)


_VIEWS = {"view", "slice", "select", "as_strided", "alias", "unsqueeze", "squeeze", "expand",
          "_reshape_alias", "reshape", "t", "transpose", "detach", "narrow", "lift_fresh",
          "_unsafe_view"}


class _DeviceOps(TorchDispatchMode):
    """Every non-view op that touches a ``meta`` tensor (the stand-in device): on a GPU each is
    one kernel or one copy on the step's stream. ``uploads``: the host-to-device copies."""

    def __init__(self):
        super().__init__()
        self.ops, self.uploads = [], 0

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        name = func.overloadpacket.__name__
        flat = [a for a in list(args) + list(kwargs.values()) if torch.is_tensor(a)]
        outs = out if isinstance(out, (tuple, list)) else [out]
        on_dev = any(t.device.type == "meta" for t in flat + [o for o in outs if torch.is_tensor(o)])
        if on_dev and name not in _VIEWS:
            self.ops.append(name)
            if name == "_to_copy" and any(t.device.type == "cpu" for t in flat):
                self.uploads += 1
        return out


class StepInputsTest(unittest.TestCase):
    def test_ep_step_inputs_ride_one_copy(self):
        from tnd import model_runner as mr
        from tnd.layout_config import ServeLayout, layout_env_decisions
        ep = {d.name: d for d in layout_env_decisions(ServeLayout("ep", 4, ""), {})}
        self.assertEqual(ep["TND_RUNNER_PACKED_INPUTS"].value, "1")
        one = {d.name: d for d in layout_env_decisions(ServeLayout("single", 1, ""), {})}
        self.assertEqual(one["TND_RUNNER_PACKED_INPUTS"].value, "0")
        with mock.patch.dict(os.environ, {"TND_RUNNER_PACKED_INPUTS": "1"}):
            self.assertTrue(mr.packed_inputs_on())

        # a lg4 c128 decode step on one rank: 32 rows, every row's token in flight, a block
        # table of 2,126 columns of which the step reads 32
        r = types.SimpleNamespace(device="meta", _kvb=types.SimpleNamespace(block_size=128),
                                  _bt_full=None, max_num_seqs=128, _last_token_store=None)
        for name in ("_h2d_long", "_bt_table", "_narrow_bt_need", "_h2d_packed",
                     "_ensure_last_token_store"):
            setattr(r, name, getattr(mr.GenerationModelRunner, name).__get__(r))
        r._ensure_last_token_store(255)
        B = 32
        batch = {"token_ids": np.zeros(B, np.int32), "positions": np.full(B, 3000, np.int32),
                 "slot_mapping": np.arange(B, dtype=np.int32),
                 "block_table": np.arange(B * 2126, dtype=np.int32).reshape(B, 2126),
                 "seq_lens": np.full(B, 3001, np.int32),
                 "query_start_loc": np.arange(B + 1, dtype=np.int32),
                 "sample_indices": np.arange(B, dtype=np.int32),
                 "row_token_in_flight": np.ones(B, np.uint8),
                 "req_indices": np.arange(B, dtype=np.int64)}
        r._h2d_packed(batch, B, B, narrow_seq_len=3001)      # first step makes the table
        with _DeviceOps() as seen:
            out = r._h2d_packed(batch, B, B, narrow_seq_len=3001)
        self.assertEqual(len(out), 7)
        self.assertEqual(tuple(out[3].shape), (B, 2126))
        # one upload, then the in-flight gather and scatter and the narrow table's copy; the
        # unpacked road made 9 uploads and 8 more device ops for the same step (nsys, arm H)
        self.assertEqual(seen.uploads, 1, seen.ops)
        self.assertLessEqual(len(seen.ops), 4, seen.ops)


if __name__ == "__main__":
    unittest.main()
