"""DeepSeek-V4 MTP verify graphs: every key captured at load (M1c, CPU).

V4 MTP production, M1 item (c).

A verify step with B running requests runs 2B token rows. `_decode_pairs`
replays a `_VerifyGraphs` graph when `bucket_for(B)` finds a bucket; the
buckets count sequences B, not token rows. Until M1c each key was captured on
first use, inside a served step, and its memory came after the KV pool was
sized. These tests hold:

* every B from 1 to ``max_num_seqs`` has a bucket, powers of two or not (the
  buckets are the decode graph runner's, which always add ``max_num_seqs``);
* `verify_graph_keys` lists the non-selecting key of every bucket, plus one key
  per selecting lane width when selecting graphs are on;
* `capture_verify_graphs` captures exactly those keys, refuses (and says why)
  before the arenas exist, and does nothing without MTP;
* the model runner calls it after the selecting family, so the startup memory
  probe, which runs the same families, counts the graphs;
* the decode warmup records none of the runner's own decode graphs for this
  model, runs one eager forward instead, and leaves the verify keys as they
  were; with MTP off the model captures its own non-selecting decode lane;
* a 1-token decode step takes the non-selecting lane only with a positive
  ``max_seq_len`` under the limit;
* under expert parallelism (E4 of) every rank captures
  the same keys in one order, with the main layers padded to ``2 Bb`` and the MTP FFN
  to ``W_mtp``; a key lost on one rank is dropped on all; ranks with unequal rows
  replay the key of ``T_group / 2`` rows, and the convoy's buckets are the widths
  ``2 Bb``.

Run: ``PYTHONPATH=python python tests/test_v4_verify_graphs_at_load.py``.
"""
from __future__ import annotations

import logging
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

import tnd.models.deepseek_v4_runner as R  # noqa: E402
from tnd.cuda_graph import _DEFAULT_BUCKETS  # noqa: E402

_LIMIT = 2051            # V4-Flash: (index_topk + 1) * 4 - 1
_COLS, _BS = 8192, 128   # the LLM API's auto-derived table: 1,048,576 tokens


def runner_buckets(max_num_seqs: int) -> list:
    """`CUDAGraphRunner.__init__`'s rule: the default buckets up to
    ``max_batch_size``, plus ``max_batch_size`` itself."""
    return sorted({b for b in _DEFAULT_BUCKETS if b <= max_num_seqs} | {max_num_seqs})


class _Model(R.V4ForCausalLM):
    """No stack: the two facts the keys need come from constants."""

    graph_ctx_limit = _LIMIT

    def __init__(self, buckets, select=True, bound=True, mtp=True):  # noqa: D107 -- no nn.Module init needed
        object.__setattr__(self, "_verify_graphs", R._VerifyGraphs(buckets) if mtp else None)
        object.__setattr__(self, "_select_graphs", R._SelectGraphs(buckets) if select else None)
        object.__setattr__(self, "_win", types.SimpleNamespace(block_size=_BS) if bound else None)
        object.__setattr__(self, "_comps", {"index": object()} if bound else {})
        object.__setattr__(self, "_trash_block", 7 if bound else None)
        object.__setattr__(self, "_bt_like", (_COLS, torch.int64) if bound else None)
        object.__setattr__(self, "_spec_draft", torch.zeros(4) if bound else None)
        object.__setattr__(self, "stack", types.SimpleNamespace(
            lm_head=types.SimpleNamespace(weight=torch.zeros(1))))

    def _indexed_ratio(self):
        return 4

    def _ep_moes(self):
        return []

    def __getattr__(self, name):  # nn.Module's lookup needs _parameters; there are none
        raise AttributeError(name)

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)


class BucketCoverageTest(unittest.TestCase):
    def test_every_batch_up_to_max_num_seqs_has_a_bucket(self):
        for mns in list(range(1, 300)) + [384, 512]:
            g = R._VerifyGraphs(runner_buckets(mns))
            for B in range(1, mns + 1):
                Bb = g.bucket_for(B)
                self.assertIsNotNone(Bb, f"max_num_seqs={mns}, B={B}")
                self.assertGreaterEqual(Bb, B)
            self.assertEqual(g.bucket_for(mns), mns)
            self.assertIsNone(g.bucket_for(mns + 1))

    def test_the_named_cases(self):
        self.assertEqual(runner_buckets(32)[-1], 32)
        self.assertEqual(runner_buckets(128), [1, 2, 4, 8, 16, 32, 64, 128])
        self.assertEqual(runner_buckets(256), [1, 2, 4, 8, 16, 32, 64, 128, 256])
        self.assertEqual(runner_buckets(100), [1, 2, 4, 8, 16, 32, 64, 100])
        self.assertEqual(R._VerifyGraphs(runner_buckets(100)).bucket_for(65), 100)


class VerifyGraphKeysTest(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "1"})
        self.env.start()
        os.environ.pop("TND_V4_SELECT_GRAPH_CTX", None)

    def tearDown(self):
        self.env.stop()

    def test_no_mtp_no_keys(self):
        self.assertEqual(_Model([1, 2], mtp=False).verify_graph_keys(_COLS, _BS), [])

    def test_select_off_gives_the_non_selecting_key_per_bucket(self):
        m = _Model([1, 2, 4, 128], select=False)
        self.assertEqual(m.verify_graph_keys(_COLS, _BS),
                         [(128, None), (4, None), (2, None), (1, None)])

    def test_select_on_adds_every_lane_width_of_the_select_family(self):
        b = runner_buckets(128)
        m = _Model(b)
        keys = m.verify_graph_keys(_COLS, _BS)
        widths = sorted({w for _, w in m.select_graph_keys(_COLS, _BS) if w is not None})
        self.assertEqual(widths, [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144])
        self.assertEqual(len(keys), len(b) * (1 + len(widths)))
        self.assertEqual({w for _, w in keys}, {None, *widths})
        self.assertEqual([Bb for Bb, _ in keys], sorted([Bb for Bb, _ in keys], reverse=True))
        self.assertEqual(len(set(keys)), len(keys))

    def test_the_lane_widths_stop_at_the_block_table(self):
        os.environ["TND_V4_SELECT_GRAPH_CTX"] = "2048,8192,16384,32768"
        m = _Model([1, 2])
        # 64 blocks of 128 = 8,192 tokens: no wider lane is reachable
        self.assertEqual({w for _, w in m.verify_graph_keys(64, _BS)}, {None, 2048})


class CaptureAtLoadTest(unittest.TestCase):
    def _capture(self, m):
        got = []

        def capture_all(graphs, model, keys, like_bt):
            got.append((list(keys), tuple(like_bt.shape), like_bt.dtype))

        with mock.patch.object(R._VerifyGraphs, "capture_all", capture_all), \
                mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "0"}):
            m.capture_verify_graphs()
        return got

    def test_captures_every_key_with_the_block_table_shape(self):
        m = _Model([1, 2, 4], select=False)
        got = self._capture(m)
        self.assertEqual(got, [([(4, None), (2, None), (1, None)], (1, _COLS), torch.int64)])

    def test_refuses_before_the_arenas_are_bound(self):
        m = _Model([1, 2], bound=False)
        with self.assertLogs(R.logger, logging.WARNING) as cm:
            self.assertEqual(self._capture(m), [])
        self.assertIn("NOT captured at load", "\n".join(cm.output))

    def test_no_mtp_does_nothing(self):
        self.assertEqual(self._capture(_Model([1, 2], mtp=False)), [])

    def test_capture_all_skips_captured_keys(self):
        g = R._VerifyGraphs([1, 2])
        g._graphs[(2, None)] = object()
        seen = []
        g._capture = lambda model, key, Bb, like, kmax=None: seen.append((key, Bb, kmax))
        g.capture_all(None, [(2, None), (1, None), (1, 2048)], torch.empty(1, 4))
        self.assertEqual(seen, [((1, None), 1, None), ((1, 2048), 1, 2048)])


class ModelRunnerHookTest(unittest.TestCase):
    def test_verify_family_runs_after_select(self):
        from tnd.model_runner import capture_model_owned_graphs
        calls = []
        m = types.SimpleNamespace(**{
            f"capture_{n}_graphs": (lambda n=n: calls.append(n))
            for n in ("prefill", "select", "verify")})
        capture_model_owned_graphs(m)
        self.assertEqual(calls, ["prefill", "select", "verify"])


class _FakeDecodeGraphs:
    """The parts of `CUDAGraphRunner` the decode warmup touches: the static inputs, the
    warm-up forward and `capture_all`."""

    kv_cache = None

    def __init__(self, buckets):
        n = max(buckets)
        self.buckets = tuple(buckets)
        for name in ("token_ids", "positions", "slot_mapping", "seq_lens"):
            setattr(self, f"_in_{name}", torch.zeros(n, dtype=torch.long))
        self._in_query_start_loc = torch.zeros(n + 1, dtype=torch.long)
        self._in_block_table = torch.full((n, 4), 9, dtype=torch.long)
        self.forwards, self.captured = [], []

    def _forward_and_sample(self, bucket, **kw):
        self.forwards.append((bucket, kw["num_decodes"], set(kw["slot_mapping"].tolist()),
                              int(kw["block_table"].abs().sum())))

    def capture_all(self, barrier=None):
        self.captured.extend(self.buckets)


def _mtp_model(b, mtp=True, ep_dispatcher=False, tp_group=False):
    """`_Model` with the stack facts the load-time skips read: the MTP block, each MoE
    layer's EP dispatcher (attached at world 1 too, where `_ep_moes` stays empty), and the
    TP group."""
    m = _Model(b, mtp=mtp)
    ffn = types.SimpleNamespace(stacked=True,
                                _ep_dispatcher=object() if ep_dispatcher else None)
    mtp_blk = types.SimpleNamespace(ffn=types.SimpleNamespace(stacked=True)) if mtp else None
    m.stack = types.SimpleNamespace(lm_head=m.stack.lm_head, mtp=mtp_blk,
                                    blocks=[types.SimpleNamespace(ffn=ffn)])
    if tp_group:
        m._tp_group = object()
    return m


class DecodeWarmupUnderMtpTest(unittest.TestCase):
    """With MTP on and no collective in the forward the decode warmup records none of the
    model runner's own decode graphs: verify rows replay `_VerifyGraphs`, and 0 of 88,186
    decode-only steps held a 1-token row on K = 1 traffic (2026-11-27). It still runs one
    eager forward, which binds the arenas the verify capture needs."""

    def _warm(self, m):
        from tnd.model_runner import GenerationModelRunner
        gr = _FakeDecodeGraphs(runner_buckets(128))
        runner = types.SimpleNamespace(model=m, _graph_runner=gr, _decode_graphs_skipped=False,
                                       _decode_graphs_through_planner=lambda host: False)
        with mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "1"}):
            keys = m.verify_graph_keys(_COLS, _BS)
            why = GenerationModelRunner._warm_decode_graphs(runner, None)
            self.assertEqual(m.verify_graph_keys(_COLS, _BS), keys)
        return why, gr, runner, keys

    def test_mtp_off_ep_records_nothing_and_keeps_the_verify_keys(self):
        why, gr, runner, keys = self._warm(_mtp_model(runner_buckets(128)))
        self.assertIn("88,186", why)
        self.assertEqual(gr.captured, [])
        self.assertTrue(runner._decode_graphs_skipped)
        # one eager forward at the top bucket, dummy rows: no KV write, block 0
        self.assertEqual(gr.forwards, [(128, 128, {-1}, 0)])
        self.assertEqual(len(keys), 8 * 9)     # 8 buckets x (non-selecting + 8 lane widths)

    def test_mtp_off_tp_or_an_ep_dispatcher_captures_the_models_own_decode_graphs(self):
        # MTP off, a TP group, or an EP dispatcher at world 1 (`_ep_moes` empty): the runner
        # records none of its decode graphs, and the model captures its own at load, the
        # non-selecting lane beside the 8 selecting lane widths of every bucket.
        b = runner_buckets(128)
        for kw in ({"mtp": False}, {"tp_group": True}, {"ep_dispatcher": True}):
            m = _mtp_model(b, **kw)
            self.assertFalse(m.mtp_skips_load_decode_graphs(), kw)
            why, gr, runner, _ = self._warm(m)
            self.assertIn("records its own decode graphs", why, kw)
            self.assertEqual(gr.captured, [], kw)
            self.assertEqual(gr.forwards, [(128, 128, {-1}, 0)], kw)
            self.assertTrue(runner._decode_graphs_skipped, kw)
            got = []
            record = (lambda g, model, keys, like, host=None: got.append(list(keys)))
            env = {"TND_V4_SELECT_GRAPHS": "1"}
            with mock.patch.object(R._SelectGraphs, "capture_all", record), \
                    mock.patch.dict(os.environ, env):
                m.capture_select_graphs()
                self.assertGreater(m.decode_lane_families(_COLS, _BS), 0, kw)
            self.assertEqual([len(k) for k in got], [len(b) * 9], kw)
            self.assertEqual({k for k in got[0] if k[1] is None}, {(Bb, None) for Bb in b}, kw)

    def test_mtp_off_the_plain_lane_is_keyed_even_with_selection_off(self):
        # The model owns the plain decode graphs whenever it can capture, not only when
        # the selecting family is on: TND_V4_SELECT_GRAPHS=0 leaves the non-selecting lane.
        b = runner_buckets(128)
        m = _mtp_model(b, mtp=False)
        self.assertIsNotNone(m.plain_decode_graphs_skip())
        with mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "0"}):
            self.assertEqual(m.select_graph_keys(_COLS, _BS),
                             [(Bb, None) for Bb in sorted(b, reverse=True)])
            self.assertEqual(m.decode_lane_families(_COLS, _BS), 0)


class MtpUnderEpLoadTest(unittest.TestCase):
    """Items 6 and 9 of the last E3b piece of, as E4 left
    them. MTP on and every MoE layer exchanging with peers (`_ep_moes` not empty): the
    pad-mode predicate holds. The decode family and the prefill and chunk families skip at
    load, each with its reason. The verify family captures under EP since E4
    (`EpVerifyCaptureTest`). An EP world of 1 (a dispatcher, no peer) keeps the predicate
    False (`DecodeWarmupUnderMtpTest`)."""

    def _ep_model(self):
        m = _mtp_model(runner_buckets(128), ep_dispatcher=True)
        m._ep_moes = lambda: [b.ffn for b in m.stack.blocks]
        return m

    def test_only_the_verify_family_captures_at_load_under_ep(self):
        m = self._ep_model()
        self.assertTrue(m.mtp_skips_load_decode_graphs())
        self.assertIsNotNone(m.plain_decode_graphs_skip())
        got = []
        with mock.patch.object(R._SelectGraphs, "capture_all",
                               lambda *a, **kw: got.append("select")), \
                mock.patch.object(R._VerifyGraphs, "capture_all",
                                  lambda *a, **kw: got.append("verify")), \
                mock.patch.object(R, "_PrefillGraphs",
                                  lambda *a, **kw: got.append("prefill")), \
                mock.patch.object(_Model, "supports_cuda_graph", True, create=True), \
                mock.patch.object(R, "prefill_graphs_on", lambda: True), \
                mock.patch("tnd.kernels.v4_decode_fused.prefill_fused_on", lambda: True), \
                mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "1"}):
            m.stack.lm_head.weight = types.SimpleNamespace(is_cuda=True, dtype=torch.bfloat16,
                                                           device="cpu")
            self.assertEqual(0, m.decode_lane_families(_COLS, _BS))
            with self.assertLogs(R.logger, logging.WARNING) as cm:
                m.capture_select_graphs()
                m.capture_prefill_graphs()
                m.capture_verify_graphs()
        self.assertEqual(["verify"], got)
        text = "\n".join(cm.output)
        self.assertIn("under expert parallelism none is captured on first use", text)
        self.assertIn("MTP under expert parallelism: every prompt-bearing convoy step", text)
        self.assertNotIn("verify graphs NOT captured", text)


class _Moe:
    """An exchanging MoE layer: the pad the forward sets on it is all it holds."""

    def __init__(self, name):
        self.name, self._ep_pad_rows = name, None

    def ep_exchanges(self):
        return True


class _Group:
    """The dispatcher's byte all-to-all at load, between in-process ranks (threads):
    each call returns every rank's values, rank order (`tnd._ep_load_agree._rows`)."""

    def __init__(self, world):
        import threading
        self.world, self.vals = world, [None] * world
        # a rank left waiting for a peer that never comes fails after 10 s, not never
        self.bar = threading.Barrier(world, timeout=10)
        self.count = [0] * world     # collectives each rank made

    def exchange_of(self, rank):
        def exchange(t):
            self.count[rank] += 1
            self.vals[rank] = t.clone()
            self.bar.wait()
            out = torch.stack(list(self.vals))
            self.bar.wait()
            return out
        return exchange


def _ep_rank(buckets, cols, bound, fail_at=(), warm_fail_at=()):
    """One EP rank's model under MTP: two exchanging main layers, an exchanging MTP FFN,
    the exchange-pad bound ``bound``, a block table of ``cols`` blocks. Its `_verify_rows`
    logs the pads every exchanging FFN holds while it runs (warm-ups and recording), and
    raises in the recording (the third call of a key) at the buckets in ``fail_at``, in
    the first warm-up at the buckets in ``warm_fail_at``."""
    m = _Model(buckets)
    m.stack.mtp = object()          # MTP on: `spec_active`
    moes, mtp = [_Moe("layer0"), _Moe("layer1")], _Moe("mtp")
    m._ep_moes = lambda: moes
    m._ep_mtp_moe = lambda: mtp
    m._ep_pad_bound = bound
    m._bt_like = (cols, torch.int64)
    m._spec_slot_space = 4
    m.calls = []

    def verify_rows(ids0, pos_g, sl_g, bt1, n, slots, select_kmax=None):
        Bb = int(ids0.shape[0])
        m.calls.append((Bb, select_kmax, tuple(x._ep_pad_rows for x in moes), mtp._ep_pad_rows))
        nth = sum(1 for c in m.calls if c[:2] == (Bb, select_kmax))
        if (Bb in fail_at and nth == 3) or (Bb in warm_fail_at and nth == 1):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
        return (torch.zeros(2 * Bb, 3), torch.zeros(Bb, dtype=torch.long),
                torch.zeros(Bb, dtype=torch.int32), torch.zeros(Bb, 2, dtype=torch.int32))
    m._verify_rows = verify_rows
    return m


def _no_cuda_capture():
    """The CUDA parts of `_VerifyGraphs._capture`, made host no-ops."""
    import contextlib
    stream = types.SimpleNamespace(wait_stream=lambda s: None)
    graph = lambda: types.SimpleNamespace(replay=lambda: None)  # noqa: E731
    return [mock.patch.object(torch.cuda, "graph_pool_handle", lambda: None),
            mock.patch.object(torch.cuda, "current_stream", lambda *a: stream),
            mock.patch.object(torch.cuda, "stream", lambda s: contextlib.nullcontext()),
            mock.patch.object(torch.cuda, "synchronize", lambda *a: None),
            mock.patch.object(torch.cuda, "CUDAGraph", graph),
            mock.patch.object(R, "stable_stream", lambda name: stream),
            mock.patch.object(R, "graph_capture",
                              lambda g, **kw: contextlib.nullcontext())]


class EpVerifyCaptureTest(unittest.TestCase):
    """E4 of, the files table's first CPU case. Under EP the
    verify keys are captured at load on every rank, in one order, at ``Bb = b / 2`` for
    every convoy width ``b = 2 Bb``, with the main layers padded to ``2 Bb`` and the MTP
    FFN to ``W_mtp = _decode_pad(2 Bb)``, inside the warm-ups and the recording. Two ranks
    whose block tables reach different lane widths capture the same list (the shorter);
    a key that fails on one rank is dropped on both."""

    def _load(self, ranks):
        import threading
        grp = _Group(len(ranks))
        errs = []

        def run(r, m):
            try:
                m.capture_verify_graphs()
            except BaseException as e:  # noqa: BLE001 -- reported below
                errs.append(e)
        for r, m in enumerate(ranks):
            m._ep_load_exchange = (lambda r=r: grp.exchange_of(r))
        patches = _no_cuda_capture()
        for p in patches:
            p.start()
        try:
            threads = [threading.Thread(target=run, args=(r, m)) for r, m in enumerate(ranks)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(30)
        finally:
            for p in reversed(patches):
                p.stop()
        self.assertEqual([], errs)
        self.assertFalse(any(t.is_alive() for t in threads), "a rank still waits")
        return grp

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "1",
                                                "TND_V4_SELECT_GRAPH_CTX": "2048,8192,16384"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_keys_at_half_the_convoy_width_in_one_order_with_the_mtp_pad(self):
        b = [1, 2, 4, 8]
        # rank 0's table (128 blocks of 128 = 16,384 tokens) reaches the 2,048 and 4,096
        # lane widths, rank 1's (16 blocks = 2,048 tokens) only 2,048
        r0, r1 = _ep_rank(b, 128, bound=4), _ep_rank(b, 16, bound=4)
        self.assertEqual({w for _, w in r0.verify_graph_keys(128, _BS)}, {None, 2048, 4096})
        self.assertEqual({w for _, w in r1.verify_graph_keys(16, _BS)}, {None, 2048})
        self._load([r0, r1])
        want = [(Bb, w) for Bb in (8, 4, 2, 1) for w in (None, 2048)]
        for m in (r0, r1):
            # every key: two warm-ups and the recording, in the agreed order
            self.assertEqual([c[:2] for c in m.calls], [k for k in want for _ in range(3)])
            for Bb, _, main, mtp_pad in m.calls:
                self.assertEqual(main, (2 * Bb, 2 * Bb))         # T_group = 2 Bb
                self.assertEqual(mtp_pad, min(2 * Bb, 4))        # W_mtp = _decode_pad(2 Bb)
            g = m._verify_graphs
            self.assertEqual(set(g._graphs), set(want))
            self.assertEqual(g.ep_pads_at[(8, None)], (16, 4))
            self.assertEqual(m.captured_verify_widths(), [[2, 4, 8, 16], [2, 4, 8, 16]])
            # the pads are cleared after the captures
            self.assertEqual([x._ep_pad_rows for x in m._ep_moes()], [None, None])
            self.assertIsNone(m._ep_mtp_moe()._ep_pad_rows)
        # the convoy's bucket list: the token widths 2 Bb, capped at
        # min(2 x max_num_seqs, max_num_tokens) (here max_num_seqs 4: 8; budget 12)
        from tnd.serve import export_convoy_buckets
        env = {"TND_EP_WORLD_SIZE": "2"}
        r0._mtp_convoy_on = lambda: True
        runner = types.SimpleNamespace(model=r0, _graph_runner=None)
        self.assertEqual(export_convoy_buckets(env, runner, 4, max_num_tokens=12), "2,4,8")
        self.assertEqual(env["TND_EP_CONVOY_BUCKETS"], "2,4,8")
        self.assertEqual(export_convoy_buckets(env, runner, 8, max_num_tokens=12), "2,4,8")

    def test_a_key_that_fails_on_one_rank_is_dropped_on_every_rank(self):
        b = [1, 2, 4]
        r0, r1 = _ep_rank(b, 16, bound=8), _ep_rank(b, 16, bound=8, fail_at=(4,))
        with self.assertLogs(R.logger, logging.WARNING) as cm:
            self._load([r0, r1])
        for m in (r0, r1):
            self.assertEqual(set(m._verify_graphs._graphs),
                             {(2, None), (2, 2048), (1, None), (1, 2048)})
            self.assertEqual(m._verify_graphs.failed, {(4, None), (4, 2048)})
            self.assertEqual(m.captured_verify_widths(), [[2, 4], [2, 4]])
        self.assertIn("dropped on every rank", "\n".join(cm.output))

    def test_a_rank_that_cannot_allocate_drops_the_key_before_any_warm_up(self):
        # Rank 1's buffers for bucket 4 fail (`_prepare`). The first agreement of the key
        # drops it on both ranks: neither rank runs a warm-up of bucket 4, and both make
        # the same number of collectives (3 up front + 2 per kept key + 1 per dropped key).
        b = [1, 2, 4]
        r0, r1 = _ep_rank(b, 16, bound=8), _ep_rank(b, 16, bound=8)
        real = R._VerifyGraphs._alloc

        def alloc(g, model, Bb, like_bt):
            if model is r1 and Bb == 4:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (test)")
            return real(g, model, Bb, like_bt)
        with mock.patch.object(R._VerifyGraphs, "_alloc", alloc), \
                self.assertLogs(R.logger, logging.WARNING) as cm:
            grp = self._load([r0, r1])
        for m in (r0, r1):
            self.assertEqual(set(m._verify_graphs._graphs),
                             {(2, None), (2, 2048), (1, None), (1, 2048)})
            self.assertEqual(m._verify_graphs.failed, {(4, None), (4, 2048)})
            self.assertNotIn(4, {c[0] for c in m.calls}, "a warm-up of the dropped key ran")
        self.assertEqual(grp.count, [3 + 2 * 4 + 1 * 2] * 2)
        text = "\n".join(cm.output)
        self.assertIn("(4, None) failed here OutOfMemoryError", text)
        self.assertIn("(4, None) failed on a peer", text)

    def test_a_rank_without_verify_graphs_makes_every_rank_capture_nothing(self):
        # Rank 1 started with TND_V4_VERIFY_GRAPH=0: no `_VerifyGraphs`, MTP still on. It
        # answers the first agreement "cannot capture" instead of returning before it, so
        # rank 0 does not wait there, and neither rank captures a key.
        b = [1, 2, 4]
        r0, r1 = _ep_rank(b, 16, bound=8), _ep_rank(b, 16, bound=8)
        r1._verify_graphs = None
        with self.assertLogs(R.logger, logging.WARNING) as cm:
            grp = self._load([r0, r1])
        self.assertEqual(grp.count, [1, 1])
        self.assertEqual({}, r0._verify_graphs._graphs)
        self.assertEqual([], r0.calls + r1.calls)
        text = "\n".join(cm.output)
        self.assertIn("a peer rank cannot capture them", text)
        self.assertIn("TND_V4_VERIFY_GRAPH is off on this rank", text)

    def test_mtp_off_under_ep_makes_no_collective(self):
        m = _ep_rank([1, 2], 16, bound=8)
        m.stack.mtp, m._verify_graphs = None, None
        m._ep_load_exchange = lambda: self.fail("MTP off asked for the load exchange")
        m.capture_verify_graphs()

    def test_a_warm_up_failure_stops_the_start(self):
        # A warm-up exchanges, so a rank whose warm-up raises cannot meet its peers at the
        # key's second agreement: `LoadSequenceBroken`, which the model runner re-raises.
        # One rank against a peer that always answers "ok" (the peer's wait is the case
        # the code comment names as not covered).
        from tnd._ep_load_agree import LoadSequenceBroken
        from tnd.model_runner import capture_model_owned_graphs
        m = _ep_rank([1, 2], 16, bound=8, warm_fail_at=(2,))
        m._ep_load_exchange = lambda: (lambda t: torch.stack([t, torch.ones_like(t)]))
        patches = _no_cuda_capture()
        for p in patches:
            p.start()
        try:
            with self.assertRaises(LoadSequenceBroken) as cm:
                capture_model_owned_graphs(m)
        finally:
            for p in reversed(patches):
                p.stop()
        self.assertIn("a warm-up failed on this rank", str(cm.exception))
        self.assertEqual({}, m._verify_graphs._graphs)


class ConvoyExportLogTest(unittest.TestCase):
    """A captured verify width the convoy's bucket list leaves out is named in one log line
    (`tnd.serve.export_convoy_buckets`); the exported list is unchanged."""

    def test_a_width_above_1024_is_named(self):
        from tnd import serve
        model = types.SimpleNamespace(_mtp_convoy_on=lambda: True,
                                      captured_verify_widths=lambda: [[2, 4, 2048]])
        runner = types.SimpleNamespace(model=model, _graph_runner=None)
        env = {"TND_EP_WORLD_SIZE": "2"}
        with self.assertLogs(serve.logger, logging.WARNING) as cm:
            got = serve.export_convoy_buckets(env, runner, 1024,
                                              exchange=lambda t: torch.stack([t, t]))
        self.assertEqual("2,4", got)
        line = [ln for ln in cm.output if "leave out captured MTP verify widths" in ln]
        self.assertEqual(1, len(line))
        self.assertIn("[2048]", line[0])
        self.assertIn("above 1024, the largest bucket the ranks can agree: [2048]", line[0])

    def test_nothing_logged_when_every_width_is_exported(self):
        from tnd import serve
        model = types.SimpleNamespace(_mtp_convoy_on=lambda: True,
                                      captured_verify_widths=lambda: [[2, 4, 8]])
        runner = types.SimpleNamespace(model=model, _graph_runner=None)
        with self.assertNoLogs(serve.logger, logging.WARNING):
            got = serve.export_convoy_buckets({"TND_EP_WORLD_SIZE": "2"}, runner, 4,
                                              exchange=lambda t: torch.stack([t, t]))
        self.assertEqual("2,4,8", got)


class EpVerifyLedgerTest(unittest.TestCase):
    """The real exchange ledger (`tnd._ep_ledger.ExchangeLedger`) under MTP on EP: the plan
    `ep_exchange_plan` gives an MTP convoy step (43 main layers at ``T_group``, then the MTP
    FFN at ``W_mtp``, one pad per unit: 44 units), then one verify replay
    (`_VerifyGraphs.run` calls `replayed`). The step ends complete and trusted."""

    def test_one_replay_completes_the_44_unit_plan(self):
        from tnd._ep_ledger import COMPLETE, ExchangeLedger
        m = _ep_rank([1, 2, 4, 8], 16, bound=4)
        moes = [_Moe(f"layer{i}") for i in range(43)]
        m._ep_moes = lambda: moes
        m._mtp_convoy_on = lambda: True
        T = 16
        units, segments = m.ep_exchange_plan(types.SimpleNamespace(tokens=T, has_prefill=True),
                                             {})
        self.assertEqual(44, len(units))
        self.assertEqual([(1, (T,) * 43 + (4,))], [(f, tuple(p)) for f, p in segments])
        led = ExchangeLedger()
        led.step_begin(True)
        led.plan(units, segments)
        self.assertEqual(44, led.planned)
        led.replayed()
        led.complete()
        self.assertEqual(COMPLETE, led.state)
        self.assertEqual("", led.distrust)
        self.assertEqual(44, led.done)
        self.assertEqual([], led.remaining())


class EpVerifyReplayTest(unittest.TestCase):
    """E4 of, the files table's second CPU case. Two ranks
    with unequal row counts in one convoy step of ``T_group = 16`` both replay the key of
    ``16 / 2 = 8`` rows, never `bucket_for(B)`; the exchange ledger counts each replay. A
    key whose baked pads differ from today's (the bound fell after the load), an odd width
    and a step off the convoy (no ``T_group``) run `_verify_rows` eagerly instead, and a
    missing key is never captured on first use."""

    def _rank(self, bound=8):
        m = _ep_rank([1, 2, 4, 8], 16, bound=bound)
        m._trash_block, m._spec_trash_slot = 7, 3
        g = m._verify_graphs
        replays = []
        for Bb in g.buckets:
            key = (Bb, None)
            g._graphs[key] = types.SimpleNamespace(replay=lambda Bb=Bb: replays.append(Bb))
            buf = g._alloc(m, Bb, torch.zeros(1, 16, dtype=torch.int64))
            buf.update(logits=torch.zeros(2 * Bb, 3), drafts=torch.zeros(Bb, dtype=torch.long),
                       accepted=torch.ones(Bb, dtype=torch.int32),
                       emitted=torch.zeros(Bb, 2, dtype=torch.int32))
            g._buf[key] = buf
            g.ep_pads_at[key] = (2 * Bb, min(2 * Bb, 8))     # baked with bound 8
        m._verify_graph_kmax = lambda n: (True, None)
        return m, replays

    def _step(self, m, B, T):
        ids = torch.arange(2 * B)
        pos = torch.arange(2 * B)
        sl = torch.arange(2 * B)
        bt = torch.zeros(B, 16, dtype=torch.int64)
        with mock.patch.object(R._VerifyGraphs, "can_replay", staticmethod(lambda t: True)):
            return m._decode_pairs(ids, pos, sl, bt, 100, torch.arange(B), None, ep_tokens=T)

    def test_ranks_with_unequal_rows_replay_the_bucket_of_half_the_group_width(self):
        ledger = mock.Mock()
        with mock.patch.object(R, "_LEDGER", ledger):
            for B in (3, 7, 8):
                m, replays = self._rank()
                m.calls.clear()
                out = self._step(m, B, 16)
                self.assertEqual(replays, [8], f"{B} rows")
                self.assertEqual(m.calls, [], "no eager forward beside the replay")
                self.assertEqual(tuple(out.shape), (2 * B, 3))
        self.assertEqual(ledger.replayed.call_count, 3)

    def test_eager_when_the_width_or_the_pads_do_not_match(self):
        cases = (("pad_changed", 8, 16, 4),       # the bound fell to 4 after the captures
                 ("odd_width", 7, 15, 8),
                 ("no_group_width", 2, 0, 8),      # off the convoy: no T_group
                 ("no_recording", 3, 32, 8))       # 16 rows: no such key
        for why, B, T, bound in cases:
            with self.subTest(why=why):
                m, replays = self._rank()
                m._ep_pad_bound = bound
                with mock.patch.object(R._VerifyGraphs, "can_replay",
                                       staticmethod(lambda t: True)):
                    self.assertEqual(m._ep_verify_key(B, 100, T, torch.zeros(1))[1], why)
                m.calls.clear()
                self._step(m, B, T)
                self.assertEqual(replays, [])
                self.assertEqual([c[0] for c in m.calls], [B])   # `_verify_rows` once
        # a key missing under EP is never captured on first use: its warm-ups would
        # exchange on this rank alone
        m, _ = self._rank()
        g = m._verify_graphs
        with self.assertRaisesRegex(RuntimeError, "lazy verify-graph capture"):
            g.run(m, 2, torch.zeros(2, dtype=torch.long), torch.zeros(4, dtype=torch.long),
                  torch.zeros(4, dtype=torch.long), torch.zeros(2, 16, dtype=torch.int64),
                  torch.zeros(2), kmax=2048, Bb=2)


class DecodeLaneTest(unittest.TestCase):
    """`_decode_graph_kmax`: the lane a step of 1-token decode rows replays."""

    def test_the_plain_lane_needs_a_positive_bound_under_the_limit(self):
        m = _mtp_model(runner_buckets(8), mtp=False)
        with mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "1"}):
            for n in (1, 100, _LIMIT):
                self.assertEqual(m._decode_graph_kmax(n), (True, None), n)
            # 0: no bound (`warm_decode_eager`, the rows beside MTP pairs): never a lane, so
            # `_SelectGraphs.run` never captures a non-selecting key by accident
            self.assertEqual(m._decode_graph_kmax(0), (False, None))
            # past the limit: the smallest selecting bucket that holds it (8,192 / 4)
            self.assertEqual(m._decode_graph_kmax(_LIMIT + 1), (True, 2048))
        with mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "0"}):
            self.assertEqual(m._decode_graph_kmax(_LIMIT), (True, None))
            self.assertEqual(m._decode_graph_kmax(_LIMIT + 1), (False, None))
        # MTP on, no collective: the lane is never captured at load, so the row runs eagerly
        mtp = _mtp_model(runner_buckets(8))
        self.assertTrue(mtp.mtp_skips_load_decode_graphs())
        self.assertEqual(mtp._decode_graph_kmax(100), (False, None))


class _Replayed(BaseException):
    """`CUDAGraphRunner.run` was called (BaseException: no fallback catches it)."""


class _Eager(BaseException):
    """The step reached the eager path's first input copy."""


class DecodeStepGateTest(unittest.TestCase):
    """A decode step never replays the runner's decode graphs once the warmup skipped them
    on purpose (`_decode_graphs_skipped`): `run` would capture inside a live request."""

    def _step(self, skipped):
        from tnd.model_runner import GenerationModelRunner
        from tnd.sampler import SamplingParams

        def run(**kw):
            raise _Replayed

        def h2d(*a, **k):
            raise _Eager

        gr = types.SimpleNamespace(_fi_template=None, _mla_template=None, _plan_fam=None,
                                   _collective_forward=False, run=run)
        kv = types.SimpleNamespace(cache=None, _flashinfer_runner=None, _mla_runner=None,
                                   block_size=16, head_dim=64, dtype=torch.bfloat16)
        r = types.SimpleNamespace(
            model=types.SimpleNamespace(cuda_graph_ok=lambda n: True), kv_cache=kv,
            device="cpu", max_batch_size=8, max_blocks_per_seq=4, _use_cuda_graph=True,
            _graph_runner=gr, _step_plan=None, _decode_graphs_skipped=skipped,
            _launch_split=None, _spec_verify_mask=lambda b, n: None,
            _in_flight_inputs=lambda b, n: None, _spec_slots_np=lambda b, n: None,
            _h2d_long=h2d)
        n = 2
        batch = {"num_reqs": n, "num_tokens": n, "num_decodes": n, "num_prefills": 0,
                 "token_ids": [5, 6], "positions": [3, 4], "slot_mapping": [3, 20],
                 "block_table": [[0, 0, 0, 0], [1, 0, 0, 0]], "seq_lens": [4, 5],
                 "query_start_loc": [0, 1, 2], "sample_indices": [0, 1],
                 "req_ids": [1, 2], "max_seq_len": 5}
        with mock.patch.dict(os.environ, {"TND_EP_WORLD_SIZE": ""}):
            GenerationModelRunner._forward_impl(r, batch, SamplingParams(temperature=0))

    def test_a_skipped_runner_runs_a_decode_step_eagerly(self):
        with self.assertRaises(_Eager):
            self._step(skipped=True)
        with self.assertRaises(_Replayed):     # the same step replays when nothing was skipped
            self._step(skipped=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
