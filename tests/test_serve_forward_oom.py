#!/usr/bin/env python3
"""A model forward that runs out of GPU memory does not stop the server.

- `make_forward_cb` turns a ``torch.OutOfMemoryError`` from the runner into the
  message-only `tnd.serve.ForwardOutOfMemory` (a ``MemoryError``), does not count
  it as a degraded batch, and serves the next call. Any other exception still
  propagates as itself and is counted, as before.
- The async ``launch`` does the same.
- ``TND_TEST_FORWARD_OOM=N`` makes the Nth prompt forward raise from inside the
  model (at its ``TND_TEST_FORWARD_OOM_AT_OP``-th torch call); unset, nothing is
  installed.
- The failure carries a measured fit fraction (`oom_fit_fraction`, clamped to
  [0.5, 0.9]; 0.0 when unmeasured) for the serve loop's depth cap, and the load
  seeds depth caps from the memory probe's context walk (`depth_cap_seeds`,
  `seed_prefill_depth_caps`).
- End to end through the real C++ ``_tnd_server.Server``: a forward that raises
  once is retried and every request is answered, and the server learns a depth
  cap (none with ``TND_OOM_DEPTH_CAP=0``); a request whose every prompt step
  raises gets HTTP 503 and the next request is answered; ``/metrics`` carries
  ``tnd_forward_oom_total``. Needs the built extension and a cached tokenizer;
  skips otherwise.

Host-only: fake runners stand in for the GPU.
"""
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.environ.get("TND_BUILD_DIR") or os.path.join(REPO, "build")
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(1, BUILD)

torch = pytest.importorskip("torch")
from tnd import serve as serve_mod  # noqa: E402
from tnd.serve import (DEPTH_CAP_HEADROOM, ForwardOutOfMemory, depth_cap_seeds,  # noqa: E402
                       forward_oom_bytes, install_forward_oom_injector, make_forward_cb,
                       oom_fit_fraction, seed_prefill_depth_caps)

GIB = 1 << 30
MIB = 1 << 20

OOM_MSG = ("CUDA out of memory. Tried to allocate 512.00 MiB. GPU 0 has a total capacity of "
           "178.34 GiB of which 322.00 MiB is free. Of the allocated memory 165.46 GiB is "
           "allocated by PyTorch")


def _sp(**_kw):
    return None


def _batch(n=2, prefills=1):
    return {"num_reqs": n, "num_tokens": 4096, "num_prefills": prefills,
            "num_decodes": n - prefills, "max_seq_len": 131072,
            "req_ids": np.arange(1, n + 1, dtype=np.uint64)}


class OomOnceRunner:
    """Raises torch.OutOfMemoryError on the calls listed in ``fail``."""

    def __init__(self, fail=(0,)):
        self.calls = 0
        self.fail = set(fail)
        self.recovered = 0
        self.launched = {}

    def _maybe_fail(self):
        c = self.calls
        self.calls += 1
        if c in self.fail:
            raise torch.OutOfMemoryError(OOM_MSG)

    def forward(self, batch, sp, oti):
        self._maybe_fail()
        n = int(batch["num_reqs"])
        return {"req_ids": np.asarray(batch["req_ids"][:n]), "tokens": np.full(n, 5, np.int32),
                "finished": np.zeros(n, bool)}

    def forward_launch(self, batch, sp, oti, slot):
        self._maybe_fail()
        n = int(batch["num_reqs"])
        self.launched[slot] = np.asarray(batch["req_ids"][:n]).copy()

    def forward_collect(self, slot):
        rids = self.launched.pop(slot)
        return {"req_ids": rids, "tokens": np.full(len(rids), 5, np.int32),
                "finished": np.zeros(len(rids), bool)}

    def recover_after_oom(self):
        self.recovered += 1


@pytest.fixture(autouse=True)
def _no_torch_sampling(monkeypatch):
    monkeypatch.setattr(serve_mod, "make_sampling_params", _sp)
    monkeypatch.delenv("TND_TEST_FORWARD_OOM", raising=False)


def test_sync_oom_becomes_forward_out_of_memory_and_the_next_call_works():
    r = OomOnceRunner(fail=(0,))
    cb = make_forward_cb(r, eos_token_ids=2)
    with pytest.raises(ForwardOutOfMemory) as ei:
        cb(_batch(), {}, None)
    assert isinstance(ei.value, MemoryError)
    msg = str(ei.value)
    assert "rows=2" in msg and "asked=512.00 MiB" in msg and "free=322.00 MiB" in msg
    assert "fit fraction" in msg
    # The C++ bridge reads this attribute; a float in [0.5, 0.9], or 0.0 unmeasured.
    f = ei.value.fit_fraction
    assert f == 0.0 or 0.5 <= f <= 0.9
    # message only: no chained exception keeps the failed forward's frames alive
    assert ei.value.__cause__ is None and ei.value.__context__ is None
    assert r.recovered == 1
    assert cb.degraded_stats()["batches"] == 0, "an out-of-memory is not a degraded batch"
    out = cb(_batch(), {}, None)
    assert list(out["req_ids"]) == [1, 2]


def test_forward_oom_bytes_reads_the_allocator_message():
    assert forward_oom_bytes(torch.OutOfMemoryError(OOM_MSG)) == (512 * MIB, 322 * MIB)
    assert forward_oom_bytes(RuntimeError("no numbers here")) == (None, None)


def test_fit_fraction_is_measured_and_clamped():
    # 2x B300, 2026-11-17: asked 1.00 GiB, free 0.72 GiB, after freeing 11.42 GiB.
    f = oom_fit_fraction(1 * GIB, int(0.72 * GIB), int(11.42 * GIB))
    assert f == pytest.approx(0.9 * 11.42 / (11.42 - 0.72 + 1.00), rel=1e-6)
    assert 0.87 < f < 0.88
    # A step that held far more than what comes back clamps at 0.5 ...
    assert oom_fit_fraction(4 * GIB, 0, 1 * GIB) == 0.5
    # ... and one that held next to nothing clamps at 0.9.
    assert oom_fit_fraction(1 * MIB, 10 * GIB, 10 * GIB) == 0.9
    # Anything missing or meaningless: unmeasured.
    assert oom_fit_fraction(None, 1, 1) == 0.0
    assert oom_fit_fraction(1, None, 1) == 0.0
    assert oom_fit_fraction(1, 1, None) == 0.0
    assert oom_fit_fraction(1, 1, 0) == 0.0
    assert oom_fit_fraction(0, 5 * GIB, 1 * GIB) == 0.0   # need <= 0


def test_the_raised_error_carries_the_measured_fraction(monkeypatch):
    monkeypatch.setattr(serve_mod, "_free_after_forward_oom",
                        lambda runner, **kw: ("after freeing: free 4.00 GiB", 4 * GIB))
    cb = make_forward_cb(OomOnceRunner(fail=(0,)), eos_token_ids=2)
    with pytest.raises(ForwardOutOfMemory) as ei:
        cb(_batch(), {}, None)
    want = oom_fit_fraction(512 * MIB, 322 * MIB, 4 * GIB)
    assert ei.value.fit_fraction == pytest.approx(want)
    assert f"fit fraction {want:.2f}" in str(ei.value)


class FakeProbe:
    def __init__(self, rows, walk):
        self.rows = rows
        self.walk = walk


class FakeGrower:
    def __init__(self, keep):
        self.keep = keep


class FakeRunner:
    def __init__(self, probe, keep):
        self.memory_probe = probe
        self._kv_grower = FakeGrower(keep)


class FakeServer:
    def __init__(self):
        self.learned = []

    def learn_prefill_depth_cap(self, ctx_from, rows):
        self.learned.append((ctx_from, rows))


def test_depth_cap_seeds_from_the_context_walk():
    keep = 10 * GIB
    walk = [(0, 6 * GIB), (16384, 8 * GIB), (131072, 9.5 * GIB), (245760, 11.44 * GIB)]
    seeds = depth_cap_seeds(walk, 16384, keep, 128)
    # Only peaks above 0.9 x keep = 9 GiB, at their exact starts.
    assert [s for s, _ in seeds] == [131072, 245760]
    for (start, rows), peak in zip(seeds, (9.5 * GIB, 11.44 * GIB)):
        exact = 16384 * DEPTH_CAP_HEADROOM * keep / peak
        assert rows % 128 == 0 and exact - 128 < rows <= exact
    # Nothing above the headroom: nothing seeded; never below one block.
    assert depth_cap_seeds([(0, 1 * GIB)], 16384, keep, 128) == []
    assert depth_cap_seeds([(0, 1000 * GIB)], 16384, keep, 128) == [(0, 128)]
    assert depth_cap_seeds(walk, 16384, 0, 128) == []


def test_seed_prefill_depth_caps_teaches_the_server():
    probe = FakeProbe(16384, [(0, 6 * GIB), (245760, 11.44 * GIB)])
    srv = FakeServer()
    seeds = seed_prefill_depth_caps(FakeRunner(probe, 10 * GIB), srv, 128, env={})
    assert seeds and srv.learned == seeds and seeds[0][0] == 245760
    # Switched off: nothing.
    srv = FakeServer()
    assert seed_prefill_depth_caps(FakeRunner(probe, 10 * GIB), srv, 128,
                                   env={"TND_OOM_DEPTH_CAP": "0"}) == []
    assert srv.learned == []
    # No grower (a fixed pool) or an older server: nothing, no error.
    r = FakeRunner(probe, 10 * GIB)
    r._kv_grower = None
    assert seed_prefill_depth_caps(r, FakeServer(), 128, env={}) == []
    assert seed_prefill_depth_caps(FakeRunner(probe, 10 * GIB), object(), 128, env={}) == []


def test_other_exceptions_still_propagate_and_count():
    class Bad(OomOnceRunner):
        def forward(self, batch, sp, oti):
            raise RuntimeError("paged_attention_v1: shared memory exceeds the opt-in max")
    cb = make_forward_cb(Bad(), eos_token_ids=2)
    with pytest.raises(RuntimeError, match="opt-in max"):
        cb(_batch(), {}, None)
    assert cb.degraded_stats()["batches"] == 1


def test_async_launch_oom(monkeypatch):
    monkeypatch.delenv("TND_ASYNC_SCHED", raising=False)
    r = OomOnceRunner(fail=(0,))
    cb = make_forward_cb(r, eos_token_ids=2)
    assert hasattr(cb, "launch")
    with pytest.raises(ForwardOutOfMemory):
        cb.launch(_batch(), {}, 0)
    assert cb.degraded_stats()["batches"] == 0
    cb.launch(_batch(), {}, 1)
    assert list(cb.collect(1)["req_ids"]) == [1, 2]


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])

    def forward(self, x):
        for m in self.layers:
            x = m(x)
        return x


class InjectRunner(OomOnceRunner):
    def __init__(self):
        super().__init__(fail=())
        self.model = TinyModel()
        self.mid = 0

    def forward(self, batch, sp, oti):
        self.model(torch.zeros(1))
        return super().forward(batch, sp, oti)


def test_injector_is_off_by_default():
    assert install_forward_oom_injector(InjectRunner(), env={}) is None


def test_injector_raises_from_inside_the_model_at_the_nth_prompt_forward(monkeypatch):
    monkeypatch.setenv("TND_TEST_FORWARD_OOM", "2")
    monkeypatch.setenv("TND_TEST_FORWARD_OOM_AT_OP", "1")
    r = InjectRunner()
    cb = make_forward_cb(r, eos_token_ids=2)
    cb(_batch(prefills=1), {}, None)              # prompt forward 1
    cb(_batch(prefills=0), {}, None)              # a decode step does not count
    with pytest.raises(ForwardOutOfMemory, match="injected"):
        cb(_batch(prefills=1), {}, None)          # prompt forward 2
    cb(_batch(prefills=1), {}, None)              # prompt forward 3 runs


# ---------------------------------------------------------------------------
# End to end through the C++ server.
# ---------------------------------------------------------------------------
def _tokenizer_dir():
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return None
    for repo in ("Qwen/Qwen2.5-1.5B-Instruct", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        try:
            return snapshot_download(repo, local_files_only=True)
        except Exception:  # noqa: BLE001
            continue
    return None


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _post(url, payload, timeout=30.0):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


class RowRunner:
    """Sync stub runner: raises torch.OutOfMemoryError on the given call
    numbers, and on every prompt step that carries a request whose prompt has
    ``poison_len`` tokens."""

    def __init__(self, fail=(), poison_len=None):
        self.calls = 0
        self.fail = set(fail)
        self.poison_len = poison_len

    def forward(self, batch, sp, oti):
        c = self.calls
        self.calls += 1
        n = int(batch["num_reqs"])
        if c in self.fail:
            raise torch.OutOfMemoryError(OOM_MSG)
        if self.poison_len is not None and int(batch.get("num_prefills", 0)) > 0:
            seq = np.asarray(batch["seq_lens"][:n])
            if (seq >= self.poison_len).any():
                raise torch.OutOfMemoryError(OOM_MSG)
        return {"req_ids": np.asarray(batch["req_ids"][:n], dtype=np.uint64),
                "tokens": np.full(n, 9707, dtype=np.int32), "finished": np.zeros(n, bool)}


def _serve(runner):
    import _tnd_server  # noqa: F401
    d = _tokenizer_dir()
    if d is None:
        pytest.skip("no cached tokenizer")
    port = _free_port()
    cb = make_forward_cb(runner, eos_token_ids=None)   # the stub has no forward_launch: sync loop
    srv = _tnd_server.Server(model_dir=d, forward_cb=cb, host="127.0.0.1", port=port,
                             num_blocks=256, block_size=16, max_num_seqs=8,
                             max_num_tokens=256, max_blocks_per_seq=128, vocab_size=0)
    t = threading.Thread(target=srv.serve, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            with urllib.request.urlopen(base + "/health", timeout=1.0) as r:
                if r.status == 200:
                    break
        except Exception:  # noqa: BLE001
            time.sleep(0.05)
    return srv, t, base


def _chat(base, text, max_tokens=4):
    return _post(base + "/v1/chat/completions",
                 {"model": "m", "messages": [{"role": "user", "content": text}],
                  "max_tokens": max_tokens, "temperature": 0})


def _metric(base, name):
    with urllib.request.urlopen(base + "/metrics", timeout=5) as r:
        for line in r.read().decode().splitlines():
            if line.startswith(name + " "):
                return float(line.split()[1])
    return None


@pytest.mark.skipif(not os.path.isdir(BUILD), reason="no build dir")
def test_server_retries_once_and_answers_every_request():
    pytest.importorskip("_tnd_server")
    srv, t, base = _serve(RowRunner(fail=(0,)))
    try:
        st, body = _chat(base, "hello there")
        assert st == 200, body
        assert json.loads(body)["usage"]["completion_tokens"] == 4
        st, _ = _chat(base, "and again")
        assert st == 200
        assert _metric(base, "tnd_forward_oom_total") == 1
        assert _metric(base, "tnd_forward_oom_requeued_rows_total") == 1
        assert _metric(base, "tnd_forward_oom_failed_rows_total") == 0
        # The failed step's prompt started at 0: chunks from 0 on carry fewer
        # rows from now on (half the failed step's, at least one block).
        caps = srv.prefill_depth_caps()
        assert len(caps) == 1 and caps[0][0] == 0 and caps[0][1] >= 16
    finally:
        srv.stop()
        t.join(timeout=5)


@pytest.mark.skipif(not os.path.isdir(BUILD), reason="no build dir")
def test_server_with_the_depth_cap_off_learns_nothing(monkeypatch):
    pytest.importorskip("_tnd_server")
    monkeypatch.setenv("TND_OOM_DEPTH_CAP", "0")
    srv, t, base = _serve(RowRunner(fail=(0,)))
    try:
        assert srv.oom_depth_cap() is False
        st, body = _chat(base, "hello there")
        assert st == 200, body
        assert _metric(base, "tnd_forward_oom_total") == 1
        assert srv.prefill_depth_caps() == []
    finally:
        srv.stop()
        t.join(timeout=5)


@pytest.mark.skipif(not os.path.isdir(BUILD), reason="no build dir")
def test_server_fails_a_request_that_runs_out_at_every_size_and_keeps_serving():
    pytest.importorskip("_tnd_server")
    srv, t, base = _serve(RowRunner(poison_len=120))
    try:
        st, body = _chat(base, "word " * 150)    # a prompt over 120 tokens: every prompt step raises
        assert st == 503, body
        assert "out of GPU memory" in body
        st, body = _chat(base, "short")
        assert st == 200, body
        # The prompt step is halved down to one block before the request fails, so
        # there are more than the two events of the first rule (2026-11-17: a step
        # that fits when cut smaller must not fail its request); one row fails.
        assert _metric(base, "tnd_forward_oom_total") >= 3
        assert _metric(base, "tnd_forward_oom_failed_rows_total") == 1
    finally:
        srv.stop()
        t.join(timeout=5)
