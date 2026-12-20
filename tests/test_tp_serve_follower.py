"""TP serving: rank 0 publishes each step, ranks > 0 replay it.

Before this, `tnd-server-tp` at TP 2/4/8 answered `/health` and then no request
ever completed: each rank ran its own ServeLoop, only rank 0 received traffic,
and rank 0's first collective waited forever for ranks that never stepped
(a TP serve hang reproduced on 2026-09-30).

These tests drive the pieces GPU-free:

- the `_paged_core.TpBatchChannel` publish/follow binding on a real loopback
  channel (skipped when the build has no such binding);
- the publishing callback, the follower loop, the startup handshake, the stop
  decision and the follower token check in `tnd._tp_runner`, with fakes.

No torch, no NCCL, no model.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import sys
import threading
import time
import types
import unittest
import unittest.mock

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_BUILD = os.environ.get("TND_BUILD_DIR", os.path.join(_REPO, "build"))
sys.path.insert(0, os.path.join(_REPO, "python"))

import tnd  # noqa: E402

# The .py modules come from python/tnd (the build's copies go stale between
# relinks); only the compiled extension comes from the build directory.
if os.path.isdir(os.path.join(_BUILD, "tnd")):
    tnd.__path__.append(os.path.join(_BUILD, "tnd"))

from tnd import _tp_runner as tpr  # noqa: E402

try:
    from tnd import _paged_core
    _HAS_CHANNEL = hasattr(getattr(_paged_core, "TpBatchChannel", None), "publish")
except ImportError:
    _paged_core = None
    _HAS_CHANNEL = False

_needs_channel = unittest.skipUnless(
    _HAS_CHANNEL, "needs a _paged_core build with TpBatchChannel.publish")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pair(*, timeout_ms=30000, follow_wait_ms=0):
    """Rank 0 and rank 1 of a TP world of 2, on a fresh loopback port."""
    port = _free_port()
    return [
        _paged_core.TpBatchChannel(
            world_size=2, rank=r, timeout_ms=timeout_ms,
            master_addr="127.0.0.1", port=port, follow_wait_ms=follow_wait_ms)
        for r in (0, 1)
    ]


def _bridge_batch(*, seeds: bool, bitmask: bool) -> dict:
    """A batch dict shaped exactly as forward_bridge.cpp fill_batch_dict builds it:
    2 decode rows and 1 prefill row, a [3, 5] block table, uint64 request ids."""
    b = {
        "num_reqs": 3, "num_tokens": 6, "num_decodes": 2, "num_prefills": 1,
        "max_seq_len": 77, "ep_lockstep": None,
        "block_table": np.arange(15, dtype=np.int32).reshape(3, 5),
        "slot_mapping": np.array([90, 91, -1, 17, 18, 19], dtype=np.int32),
        "seq_lens": np.array([77, 40, 4], dtype=np.int32),
        "query_start_loc": np.array([0, 1, 2, 6], dtype=np.int32),
        "token_ids": np.array([11, 22, 33, 44, 55, 66], dtype=np.int32),
        "positions": np.array([76, 39, 0, 1, 2, 3], dtype=np.int32),
        "sample_indices": np.array([0, 1, 5], dtype=np.int32),
        "req_ids": np.array([2**64 - 5, 7, 8], dtype=np.uint64),
        "req_indices": np.array([1, 0, 2], dtype=np.int32),
    }
    if bitmask:
        b["logit_bitmasks"] = np.full((3, 4752), 0xFFFFFFFF, dtype=np.uint32)
    if seeds:
        b["seeds"] = np.array([-1, 123456789012, 0], dtype=np.int64)
    return b


def _sp_dict() -> dict:
    # Values as the bridge hands them up: C++ floats widened to Python floats.
    return {
        "temperature": float(np.float32(0.7)), "top_p": float(np.float32(0.8)),
        "top_k": 20, "min_p": 0.0, "repetition_penalty": float(np.float32(1.05)),
        "frequency_penalty": 0.0, "presence_penalty": 0.0,
        "max_new_tokens": 256, "seed": -1, "logprobs": 0, "ignore_eos": False,
    }


def _assert_same_batch(case, got: dict, want: dict) -> None:
    case.assertEqual(sorted(got), sorted(want))
    for k, v in want.items():
        if isinstance(v, np.ndarray):
            case.assertEqual(got[k].dtype, v.dtype, k)
            case.assertEqual(got[k].shape, v.shape, k)
            case.assertTrue(np.array_equal(got[k], v), k)
        else:
            case.assertEqual(got[k], v, k)


class _Thread(threading.Thread):
    """Runs fn, keeping its result or exception for the main thread."""

    def __init__(self, fn):
        super().__init__(daemon=True)
        self._fn, self.result, self.error = fn, None, None

    def run(self):
        try:
            self.result = self._fn()
        except BaseException as e:  # noqa: BLE001
            self.error = e


class _RestoreSignals(unittest.TestCase):
    def setUp(self):
        self._saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    def tearDown(self):
        for s, h in self._saved.items():
            signal.signal(s, h)


# ---------------------------------------------------------------------------
# The binding, on a real loopback channel
# ---------------------------------------------------------------------------

@_needs_channel
class BindingTest(unittest.TestCase):

    def test_follower_rebuilds_the_bridge_dict_key_for_key(self):
        rank0, rank1 = _pair()
        with_opt = _bridge_batch(seeds=True, bitmask=True)
        without = _bridge_batch(seeds=False, bitmask=False)
        params = json.dumps(_sp_dict(), sort_keys=True).encode()

        def publish():
            rank0.publish(1, tpr.CONTROL_STEP, with_opt, params)
            rank0.publish(2, tpr.CONTROL_STEP, without, params)

        t = _Thread(publish)
        t.start()
        got1 = rank1.follow(1)
        got2 = rank1.follow(2)
        t.join()
        self.assertIsNone(t.error)

        control, batch, raw = got1
        self.assertEqual(control, tpr.CONTROL_STEP)
        _assert_same_batch(self, batch, with_opt)
        self.assertEqual(json.loads(raw), _sp_dict())
        _, batch, _ = got2
        _assert_same_batch(self, batch, without)  # no seeds, no bitmask keys

    def test_control_frame_carries_no_batch(self):
        rank0, rank1 = _pair()
        t = _Thread(lambda: rank0.publish(5, tpr.CONTROL_STOP, None))
        t.start()
        control, batch, raw = rank1.follow(5)
        t.join()
        self.assertIsNone(t.error)
        self.assertEqual((control, batch, raw), (tpr.CONTROL_STOP, None, b""))

    def test_capture_rendezvous_waits_for_a_late_rank_zero(self):
        # 8xH200 GLM-5.2-FP8, 2026-09-28: rank 0 opened its channel minutes
        # after the followers, and a 30 s capture barrier gave up. Here the
        # round timeout is 200 ms and rank 0 arrives 600 ms late; the
        # rendezvous waits for the startup deadline instead.
        from types import SimpleNamespace
        from unittest import mock
        port = _free_port()

        def chan(r):
            return _paged_core.TpBatchChannel(
                world_size=2, rank=r, timeout_ms=200,
                master_addr="127.0.0.1", port=port)

        with mock.patch.object(tpr, "_STARTUP_DEADLINE_MS", 5000):
            follower = SimpleNamespace(_tp_batch_channel=chan(1))
            t = _Thread(lambda: tpr.tp_capture_rendezvous(follower))
            t.start()
            time.sleep(0.6)
            tpr.tp_capture_rendezvous(SimpleNamespace(_tp_batch_channel=chan(0)))
            t.join()
        self.assertIsNone(t.error)

    def test_capture_rendezvous_is_a_no_op_without_tp(self):
        from types import SimpleNamespace
        tpr.tp_capture_rendezvous(SimpleNamespace(_tp_batch_channel=None))

    def test_publish_releases_the_gil(self):
        # Rank 0 publishes first and blocks waiting for the follower. If the
        # publish held the GIL, this thread could not wake from sleep to
        # follow, and the publish would fail at its deadline instead. The
        # follower's own wait is bounded so that failure cannot become a hang.
        rank0, rank1 = _pair(follow_wait_ms=3000)
        t = _Thread(lambda: rank0.publish(1, tpr.CONTROL_STEP,
                                          _bridge_batch(seeds=False, bitmask=False),
                                          b"{}", 3000))
        t0 = time.monotonic()
        t.start()
        time.sleep(0.2)
        rank1.follow(1)
        t.join()
        self.assertIsNone(t.error)
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_follow_releases_the_gil(self):
        rank0, rank1 = _pair(follow_wait_ms=3000)
        t = _Thread(lambda: rank1.follow(1))
        t0 = time.monotonic()
        t.start()
        time.sleep(0.2)
        rank0.publish(1, tpr.CONTROL_STEP, _bridge_batch(seeds=False, bitmask=False), b"{}")
        t.join()
        self.assertIsNone(t.error)
        self.assertLess(time.monotonic() - t0, 2.0)


@_needs_channel
class ChannelEnvTest(unittest.TestCase):
    """maybe_open_tp_batch_channel passes both waits from the env to the channel."""

    def setUp(self):
        self._env = {k: os.environ.get(k) for k in (
            "TND_TP_BATCH_TIMEOUT_MS", "TND_TP_FOLLOW_WAIT_MS", "TND_TP_BATCH_PORT")}

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _open(self):
        os.environ["TND_TP_BATCH_PORT"] = str(_free_port())
        return (tpr.maybe_open_tp_batch_channel(world=2, rank=0),
                tpr.maybe_open_tp_batch_channel(world=2, rank=1))

    def test_follow_wait_comes_from_the_env(self):
        os.environ["TND_TP_FOLLOW_WAIT_MS"] = "300"
        _rank0, rank1 = self._open()
        t0 = time.monotonic()
        with self.assertRaises(RuntimeError):
            rank1.follow(1)  # rank 0 never publishes
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_round_timeout_comes_from_the_env(self):
        os.environ["TND_TP_BATCH_TIMEOUT_MS"] = "300"
        rank0, _rank1 = self._open()
        t0 = time.monotonic()
        with self.assertRaises(RuntimeError) as cm:
            rank0.publish(1, tpr.CONTROL_STEP, None)  # rank 1 never follows
        self.assertIn("300ms", str(cm.exception))
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_unset_follow_wait_means_no_deadline(self):
        os.environ.pop("TND_TP_FOLLOW_WAIT_MS", None)
        os.environ["TND_TP_BATCH_TIMEOUT_MS"] = "200"
        rank0, rank1 = self._open()
        t = _Thread(lambda: rank1.follow(1))
        t.start()
        time.sleep(1.0)  # 5x the round timeout
        self.assertTrue(t.is_alive(), "an idle follower must keep waiting")
        rank0.publish(1, tpr.CONTROL_STOP, None)
        t.join()
        self.assertIsNone(t.error)


# ---------------------------------------------------------------------------
# Rank 0's publishing callback and stop decision
# ---------------------------------------------------------------------------

class _FakeChannel:
    def __init__(self, fail_on=None, reports=None, frames=None):
        self.published = []
        self.followed = []
        self._fail_on = fail_on
        self._reports = reports
        self._frames = list(frames or [])

    def publish(self, step_id, control, batch, params=b"", deadline_ms=0):
        if self._fail_on == control:
            raise RuntimeError(f"tnd_tp_batch rank 0 step {step_id}: rank 1 did not fetch")
        self.published.append((step_id, control, batch, params, deadline_ms))
        return self._reports or [0]

    def follow(self, step_id, report=0):
        self.followed.append((step_id, report))
        return self._frames.pop(0)


def _fake_inner(log):
    def inner(batch, sp_dict, output_token_ids):
        log.append(("forward", batch["num_reqs"]))
        n = batch["num_reqs"]
        return {"req_ids": batch["req_ids"][:n], "tokens": np.arange(n, dtype=np.int32),
                "finished": np.zeros(n, dtype=bool)}
    inner.degraded_stats = lambda: {"batches": len([e for e in log if e[0] == "crash"]),
                                    "rows": 0, "first_exc": None}
    inner.record_crash = lambda batch, exc: log.append(("crash", type(exc).__name__))
    return inner


class PublishingForwardTest(unittest.TestCase):

    def test_world_one_wraps_nothing(self):
        inner = _fake_inner([])
        self.assertIs(tpr.tp_wrap_forward_cb(inner, None), inner)

    def test_publishes_each_step_before_its_forward(self):
        log, ch = [], _FakeChannel()
        fwd = tpr.tp_wrap_forward_cb(_fake_inner(log), ch)
        sp = _sp_dict()
        batch = _bridge_batch(seeds=False, bitmask=True)
        for _ in range(3):
            fwd(batch, sp, None)
        self.assertEqual([p[0] for p in ch.published], [1, 2, 3])
        self.assertTrue(all(p[1] == tpr.CONTROL_STEP for p in ch.published))
        self.assertTrue(all(p[2] is batch for p in ch.published))
        self.assertEqual(json.loads(ch.published[0][3]), sp)
        self.assertEqual(log, [("forward", 3)] * 3)

    def test_the_publish_round_is_a_step_profile_phase(self):
        """S1 of the V4 TP prefill/decode schedule: under TND_STEP_PROFILE=1 the publish round is
        timed as `tp_publish`, one record per step with the step's row count,
        so the profile says what rank 0 pays before its forward."""
        from tnd.step_profile import STEP_PROFILE
        log, ch = [], _FakeChannel()
        fwd = tpr.tp_wrap_forward_cb(_fake_inner(log), ch)
        batch = _bridge_batch(seeds=False, bitmask=True)
        was = STEP_PROFILE.enabled
        STEP_PROFILE.enabled = True
        try:
            STEP_PROFILE._phases.pop("tp_publish", None)
            for _ in range(2):
                fwd(batch, _sp_dict(), None)
            st = STEP_PROFILE._phases["tp_publish"]
        finally:
            STEP_PROFILE.enabled = was
            STEP_PROFILE._phases.pop("tp_publish", None)
        self.assertEqual(2, int(st["n"]))
        self.assertEqual(2 * batch["num_reqs"], int(st["sum_r"]))
        self.assertGreaterEqual(st["sum_t"], 0.0)
        # off (the default): nothing is recorded
        for _ in range(2):
            fwd(batch, _sp_dict(), None)
        self.assertNotIn("tp_publish", STEP_PROFILE._phases)

    def test_params_are_reencoded_only_for_a_new_sp_dict(self):
        ch = _FakeChannel()
        fwd = tpr.tp_wrap_forward_cb(_fake_inner([]), ch)
        batch = _bridge_batch(seeds=False, bitmask=False)
        sp = _sp_dict()
        fwd(batch, sp, None)
        fwd(batch, sp, None)
        self.assertIs(ch.published[0][3], ch.published[1][3])
        greedy = dict(sp, temperature=0.0)
        fwd(batch, greedy, None)
        self.assertEqual(json.loads(ch.published[2][3])["temperature"], 0.0)

    def test_publish_failure_is_counted_and_skips_the_forward(self):
        log = []
        fwd = tpr.tp_wrap_forward_cb(_fake_inner(log), _FakeChannel(fail_on=tpr.CONTROL_STEP))
        with self.assertRaises(RuntimeError):
            fwd(_bridge_batch(seeds=False, bitmask=False), _sp_dict(), None)
        self.assertEqual(log, [("crash", "RuntimeError")])
        # The degraded line reads the same counters: a publish failure can
        # never print degraded_batches=0.
        self.assertEqual(fwd.degraded_stats()["batches"], 1)

    def test_stop_frame_takes_the_next_step_id(self):
        ch = _FakeChannel()
        fwd = tpr.tp_wrap_forward_cb(_fake_inner([]), ch)
        fwd(_bridge_batch(seeds=False, bitmask=False), _sp_dict(), None)
        fwd.publish_stop()
        self.assertEqual(ch.published[-1][:3], (2, tpr.CONTROL_STOP, None))
        self.assertEqual(ch.published[-1][4], tpr._STOP_DEADLINE_MS)

    def test_records_tp_publish_in_step_profile(self):
        from tnd.step_profile import STEP_PROFILE
        ch = _FakeChannel()
        fwd = tpr.tp_wrap_forward_cb(_fake_inner([]), ch)
        batch = _bridge_batch(seeds=False, bitmask=False)
        was_enabled, was_every = STEP_PROFILE.enabled, STEP_PROFILE.every
        STEP_PROFILE.enabled, STEP_PROFILE.every = True, 1000
        STEP_PROFILE._phases.pop("tp_publish", None)
        try:
            fwd(batch, _sp_dict(), None)
            fwd(batch, _sp_dict(), None)
            s = STEP_PROFILE.summary_all()["phases"]["tp_publish"]
            self.assertEqual(s["n"], 2)
            self.assertEqual(s["rows_total"], 6.0)
        finally:
            STEP_PROFILE._phases.pop("tp_publish", None)
            STEP_PROFILE.enabled, STEP_PROFILE.every = was_enabled, was_every


class StopFollowersTest(unittest.TestCase):

    def _fwd(self, ch):
        return tpr.tp_wrap_forward_cb(_fake_inner([]), ch)

    def test_normal_stop_sends_the_frame(self):
        ch = _FakeChannel()
        self.assertTrue(tpr.tp_stop_followers(self._fwd(ch), serve_thread_alive=False,
                                              server_failed=False))
        self.assertEqual(ch.published[-1][1], tpr.CONTROL_STOP)

    def test_engine_failure_sends_no_frame(self):
        ch = _FakeChannel()
        self.assertFalse(tpr.tp_stop_followers(self._fwd(ch), serve_thread_alive=False,
                                               server_failed=True))
        self.assertEqual(ch.published, [])

    def test_join_timeout_sends_no_frame(self):
        ch = _FakeChannel()
        self.assertFalse(tpr.tp_stop_followers(self._fwd(ch), serve_thread_alive=True,
                                               server_failed=False))
        self.assertEqual(ch.published, [])

    def test_failed_stop_publish_never_raises(self):
        fwd = self._fwd(_FakeChannel(fail_on=tpr.CONTROL_STOP))
        self.assertFalse(tpr.tp_stop_followers(fwd, serve_thread_alive=False,
                                               server_failed=False))

    def test_world_one_has_nothing_to_stop(self):
        self.assertFalse(tpr.tp_stop_followers(_fake_inner([]), serve_thread_alive=False,
                                               server_failed=False))


# ---------------------------------------------------------------------------
# Startup handshake
# ---------------------------------------------------------------------------

def _fake_runner(**over):
    gr = types.SimpleNamespace(captured_buckets=(1, 2, 4, 8))
    pgr = types.SimpleNamespace(buckets=(16, 32))
    kvc = types.SimpleNamespace(_flashinfer_runner=object(),
                                _flashinfer_prefill_runner=object(), _mla_runner=None)
    r = types.SimpleNamespace(_graph_runner=gr, _prefill_graph_runner=pgr, kv_cache=kvc,
                              dtype="torch.bfloat16")
    for k, v in over.items():
        setattr(r, k, v)
    return r


def _hello(runner, **over):
    kw = dict(model="Qwen/Qwen2.5-7B-Instruct", revision="a09a3545", block_size=16,
              max_blocks_per_seq=2048, vocab_size=151665, max_num_batched_tokens=8192,
              quantization=None, kv_cache_dtype="auto")
    kw.update(over)
    return tpr.tp_hello_values(runner, **kw)


class HandshakeTest(unittest.TestCase):

    def _rank0_msg(self, values, *, max_num_seqs=64, num_blocks=1000):
        return json.loads(json.dumps(dict(values, max_num_seqs=max_num_seqs,
                                          num_blocks=num_blocks)))

    def test_identical_ranks_agree(self):
        v = _hello(_fake_runner())
        self.assertIsNone(tpr.tp_hello_mismatch(self._rank0_msg(v), v,
                                                max_batch_size=64, num_gpu_blocks=1000))

    def test_each_differing_value_is_named(self):
        base = _hello(_fake_runner())
        cases = {
            "decode_graph_buckets": _hello(_fake_runner(
                _graph_runner=types.SimpleNamespace(captured_buckets=(1, 2, 4)))),
            "prefill_graph_buckets": _hello(_fake_runner(_prefill_graph_runner=None)),
            "flashinfer_prefill": _hello(_fake_runner(kv_cache=types.SimpleNamespace(
                _flashinfer_runner=object(), _flashinfer_prefill_runner=None,
                _mla_runner=None))),
            "dtype": _hello(_fake_runner(dtype="torch.float16")),
            "kv_cache_dtype": _hello(_fake_runner(), kv_cache_dtype="fp8_e4m3fn"),
            "block_size": _hello(_fake_runner(), block_size=32),
            "revision": _hello(_fake_runner(), revision="other"),
            "max_num_batched_tokens": _hello(_fake_runner(), max_num_batched_tokens=4096),
        }
        for key, local in cases.items():
            why = tpr.tp_hello_mismatch(self._rank0_msg(base), local,
                                        max_batch_size=64, num_gpu_blocks=1000)
            self.assertIsNotNone(why, key)
            self.assertTrue(why.startswith(key + ":"), why)

    def test_the_tp_layout_is_named_when_it_differs(self):
        """F4 of the V4 TP finishing work: a follower built with another
        V4 layout (data-parallel attention on, sequence parallelism off, the
        indexer by heads, the decode loops sequence-parallel) is refused with
        the key named; a model with no TP shard publishes None."""
        self.assertIsNone(tpr.tp_layout_of(_fake_runner()))

        def model(dpa, sp=True, index_sharded=False):
            tp = types.SimpleNamespace(world=4, dp_attention=dpa, index_sharded=index_sharded)
            stack = types.SimpleNamespace(_sp=object() if sp else None, _dp_attention=dpa)
            return types.SimpleNamespace(tp_shard=tp, stack=stack)
        base = _hello(_fake_runner(model=model(False)))
        self.assertEqual({"world": 4, "dp_attention": False, "sequence_parallel": True,
                          "index_rows": True, "decode_sp": False}, base["tp_layout"])
        self.assertIsNone(tpr.tp_hello_mismatch(self._rank0_msg(base), base,
                                                max_batch_size=64, num_gpu_blocks=1000))
        for local in (_hello(_fake_runner(model=model(True))),
                      _hello(_fake_runner(model=model(False, sp=False))),
                      _hello(_fake_runner(model=model(False, index_sharded=True)))):
            why = tpr.tp_hello_mismatch(self._rank0_msg(base), local,
                                        max_batch_size=64, num_gpu_blocks=1000)
            self.assertIsNotNone(why)
            self.assertTrue(why.startswith("tp_layout:"), why)
        with unittest.mock.patch.dict(os.environ, {"TND_V4_TP_DECODE_SP": "1"}):
            local = _hello(_fake_runner(model=model(False)))
        self.assertTrue(local["tp_layout"]["decode_sp"])
        self.assertTrue(tpr.tp_hello_mismatch(self._rank0_msg(base), local, max_batch_size=64,
                                              num_gpu_blocks=1000).startswith("tp_layout:"))

    def test_bounds_not_equalities(self):
        v = _hello(_fake_runner())
        msg = self._rank0_msg(v, max_num_seqs=64, num_blocks=1000)
        # A follower with a bigger runner and a bigger pool can replay.
        self.assertIsNone(tpr.tp_hello_mismatch(msg, v, max_batch_size=256,
                                                num_gpu_blocks=1010))
        self.assertIn("max_num_seqs", tpr.tp_hello_mismatch(
            msg, v, max_batch_size=32, num_gpu_blocks=1000))
        self.assertIn("num_blocks", tpr.tp_hello_mismatch(
            msg, v, max_batch_size=64, num_gpu_blocks=999))

    def test_rank0_schedules_the_minimum_block_count(self):
        ch = _FakeChannel(reports=[0, 1003, 998, 1001])
        self.assertEqual(tpr.tp_agree_num_blocks(ch, 0, 1000), 998)
        self.assertEqual(ch.published[0][:2], (tpr._BLOCKS_ROUND, tpr.CONTROL_BLOCKS))
        self.assertEqual(ch.published[0][4], tpr._STARTUP_DEADLINE_MS)

    def test_follower_reports_its_block_count(self):
        ch = _FakeChannel(frames=[(tpr.CONTROL_BLOCKS, None, b"")])
        self.assertEqual(tpr.tp_agree_num_blocks(ch, 2, 1003), 1003)
        self.assertEqual(ch.followed, [(tpr._BLOCKS_ROUND, 1003)])

    # The pool round: unlike the blocks round above, every rank gets the same
    # count back, because every rank allocates from it.
    def test_rank0_sends_the_minimum_pool_back(self):
        ch = _FakeChannel(reports=[0, 1003, 998, 1001])
        self.assertEqual(tpr.tp_agree_pool_blocks(ch, 0, 1000), 998)
        self.assertEqual(ch.published[0][:2],
                         (tpr._POOL_REPORT_ROUND, tpr.CONTROL_BLOCKS))
        self.assertEqual(ch.published[1][:2],
                         (tpr._POOL_AGREED_ROUND, tpr.CONTROL_BLOCKS))
        self.assertEqual(ch.published[1][3], b"998")

    def test_follower_allocates_rank0s_count_not_its_own(self):
        ch = _FakeChannel(frames=[(tpr.CONTROL_BLOCKS, None, b""),
                                  (tpr.CONTROL_BLOCKS, None, b"998")])
        self.assertEqual(tpr.tp_agree_pool_blocks(ch, 2, 1003), 998)
        self.assertEqual(ch.followed, [(tpr._POOL_REPORT_ROUND, 1003),
                                       (tpr._POOL_AGREED_ROUND, 0)])

    def test_every_rank_agrees_on_one_pool_size(self):
        # The defect this round exists for: rank 1 measured 16219 against the
        # other ranks' 16225, so its arena had no row for their trash block.
        counts = [16225, 16219, 16225, 16225]
        rank0 = tpr.tp_agree_pool_blocks(
            _FakeChannel(reports=[0] + counts[1:]), 0, counts[0])
        agreed = str(rank0).encode()
        followers = [
            tpr.tp_agree_pool_blocks(
                _FakeChannel(frames=[(tpr.CONTROL_BLOCKS, None, b""),
                                     (tpr.CONTROL_BLOCKS, None, agreed)]), r, counts[r])
            for r in (1, 2, 3)
        ]
        self.assertEqual([rank0] + followers, [16219] * 4)

    def test_follower_refuses_a_wrong_control_word_on_the_pool_round(self):
        ch = _FakeChannel(frames=[(tpr.CONTROL_BLOCKS, None, b""),
                                  (tpr.CONTROL_STEP, None, b"998")])
        with self.assertRaises(RuntimeError) as cm:
            tpr.tp_agree_pool_blocks(ch, 1, 1000)
        self.assertIn(str(tpr._POOL_AGREED_ROUND), str(cm.exception))

    def test_follower_refuses_a_mismatched_rank0(self):
        v = _hello(_fake_runner())
        msg = json.dumps(dict(v, block_size=32, max_num_seqs=64, num_blocks=10)).encode()
        ch = _FakeChannel(frames=[(tpr.CONTROL_HELLO, None, msg)])
        with self.assertRaises(RuntimeError) as cm:
            tpr.tp_check_hello(ch, v, max_batch_size=64, num_gpu_blocks=10)
        self.assertIn("block_size", str(cm.exception))


# ---------------------------------------------------------------------------
# The follower loop and the token check
# ---------------------------------------------------------------------------

class FollowLoopTest(unittest.TestCase):

    def test_replays_until_the_stop_frame(self):
        sp = json.dumps(_sp_dict()).encode()
        b = _bridge_batch(seeds=False, bitmask=False)
        ch = _FakeChannel(frames=[(tpr.CONTROL_STEP, b, sp), (tpr.CONTROL_STEP, b, sp),
                                  (tpr.CONTROL_STOP, None, b"")])
        seen = []
        n = tpr.tp_follow(lambda batch, spd, o: seen.append(spd) or
                          {"req_ids": [], "tokens": [], "finished": []}, ch)
        self.assertEqual(n, 2)
        self.assertEqual([s for s, _ in ch.followed], [1, 2, 3])
        self.assertEqual(seen[0], _sp_dict())
        self.assertIs(seen[0], seen[1])  # parsed once while the params hold

    def test_unexpected_control_word_raises(self):
        ch = _FakeChannel(frames=[(tpr.CONTROL_HELLO, None, b"{}")])
        with self.assertRaises(RuntimeError):
            tpr.tp_follow(lambda *a: None, ch)


def _decode_step(req_ids, tokens, *, prefill_rows=0, seeds=None):
    n = len(req_ids)
    b = {"num_reqs": n, "num_decodes": n - prefill_rows,
         "req_ids": np.array(req_ids, dtype=np.uint64),
         "query_start_loc": np.arange(n + 1, dtype=np.int32),
         "token_ids": np.array(tokens, dtype=np.int32)}
    if seeds is not None:
        b["seeds"] = np.array(seeds, dtype=np.int64)
    return b


def _out(req_ids, tokens):
    return {"req_ids": np.array(req_ids, dtype=np.uint64),
            "tokens": np.array(tokens, dtype=np.int32)}


class TokenCheckTest(unittest.TestCase):
    greedy = {"temperature": 0.0}
    sampled = {"temperature": 0.7}

    def test_greedy_rows_are_compared(self):
        c = tpr.TpTokenCheck()
        c.observe(_decode_step([1, 2], [5, 6]), self.greedy, _out([1, 2], [50, 60]))
        c.observe(_decode_step([1, 2], [50, 61]), self.greedy, _out([1, 2], [0, 0]))
        self.assertEqual((c.compared, c.mismatched), (2, 1))
        self.assertEqual(c.summary(), "[TND-TP-FOLLOW] compared=2 mismatched=1")

    def test_unseeded_sampling_rows_are_skipped(self):
        c = tpr.TpTokenCheck()
        c.observe(_decode_step([1], [5]), self.sampled, _out([1], [50]))
        c.observe(_decode_step([1], [51]), self.sampled, _out([1], [0]))
        self.assertEqual((c.compared, c.mismatched), (0, 0))

    def test_seeded_rows_are_compared(self):
        c = tpr.TpTokenCheck()
        c.observe(_decode_step([1, 2], [5, 6], seeds=[-1, 9]), self.sampled,
                  _out([1, 2], [50, 60]))
        c.observe(_decode_step([1, 2], [51, 60], seeds=[-1, 9]), self.sampled,
                  _out([1, 2], [0, 0]))
        self.assertEqual((c.compared, c.mismatched), (1, 0))

    def test_a_further_prefill_chunk_is_skipped(self):
        c = tpr.TpTokenCheck()
        c.observe(_decode_step([1], [5], prefill_rows=1), self.greedy, _out([1], [50]))
        # Request 1 is still a prefill row: the partial prefill's token was
        # discarded, so its input token is a prompt token, not rank 0's sample.
        c.observe(_decode_step([1], [7], prefill_rows=1), self.greedy, _out([1], [70]))
        self.assertEqual(c.compared, 0)
        c.observe(_decode_step([1], [70]), self.greedy, _out([1], [0]))
        self.assertEqual((c.compared, c.mismatched), (1, 0))

    def test_off_by_default(self):
        os.environ.pop("TND_TP_FOLLOWER_CHECK", None)
        self.assertIsNone(tpr.tp_follower_check_from_env())


# ---------------------------------------------------------------------------
# A follower's whole serving life, against a real rank 0
# ---------------------------------------------------------------------------

@_needs_channel
class FollowerMainTest(_RestoreSignals):

    def _follower(self, rank1, log, check=None):
        values = _hello(_fake_runner())
        return lambda: tpr.tp_follower_main(
            rank1, _fake_inner(log), hello_values=values, max_batch_size=64,
            num_gpu_blocks=1000, report=lambda: log.append("report"),
            teardown=lambda: log.append("teardown"), check=check)

    def _rank0_startup(self, rank0):
        tpr.tp_publish_hello(rank0, _hello(_fake_runner()), max_num_seqs=64,
                             num_blocks=1000)
        tpr.tp_ready(rank0)

    def test_stop_frame_ends_it_and_a_signal_alone_does_not(self):
        rank0, rank1 = _pair()
        fwd = tpr.tp_wrap_forward_cb(_fake_inner([]), rank0)
        greedy = dict(_sp_dict(), temperature=0.0)

        def rank0_life():
            self._rank0_startup(rank0)
            fwd(_bridge_batch(seeds=False, bitmask=True), greedy, None)
            fwd(_bridge_batch(seeds=True, bitmask=False), greedy, None)
            time.sleep(0.2)
            os.kill(os.getpid(), signal.SIGTERM)  # the launcher's stop_group
            time.sleep(0.3)
            return tpr.tp_stop_followers(fwd, serve_thread_alive=False, server_failed=False)

        t = _Thread(rank0_life)
        t.start()
        log = []
        steps = self._follower(rank1, log)()
        t.join()
        self.assertIsNone(t.error)
        self.assertTrue(t.result, "the stop frame must reach the follower")
        self.assertEqual(steps, 2)
        self.assertEqual(log, [("forward", 3), ("forward", 3), "report", "teardown"])

    def test_error_frame_ends_it_non_zero_after_teardown(self):
        # World 3 with rank 2 never started: rank 0's hello round fails, and
        # rank 1 receives the error frame naming rank 2.
        port = _free_port()
        rank0, rank1 = (_paged_core.TpBatchChannel(
            world_size=3, rank=r, timeout_ms=500, master_addr="127.0.0.1", port=port)
            for r in (0, 1))

        def rank0_life():
            with self.assertRaises(RuntimeError):
                rank0.publish(tpr._HELLO_ROUND, tpr.CONTROL_HELLO, None, b"{}", 500)

        t = _Thread(rank0_life)
        t.start()
        log = []
        with self.assertRaises(RuntimeError) as cm:
            self._follower(rank1, log)()
        t.join()
        self.assertIsNone(t.error)
        self.assertIn("rank 2", str(cm.exception))
        self.assertEqual(log, ["report", "teardown"])

    def test_lost_rank0_ends_it_non_zero_after_teardown(self):
        rank0, rank1 = _pair()
        holder = {"rank0": rank0}
        del rank0

        def rank0_life():
            self._rank0_startup(holder["rank0"])
            time.sleep(0.3)
            holder.clear()  # rank 0's process exits: the channel closes

        t = _Thread(rank0_life)
        t.start()
        log = []
        with self.assertRaises(RuntimeError):
            self._follower(rank1, log)()
        t.join()
        self.assertIsNone(t.error)
        self.assertEqual(log, ["report", "teardown"])


if __name__ == "__main__":
    unittest.main()
