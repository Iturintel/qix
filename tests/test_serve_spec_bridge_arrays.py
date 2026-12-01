"""The server bridge reads a self-drafting model's speculative result (M1a).

plan-2026-11-09 M1a. A server running DeepSeek-V4 MTP takes the plain forward
callback, and its result reaches the C++ bridge (`forward_bridge.cpp`) in two
new shapes:
- on a step with verify rows, ``emitted_token_ids`` is ONE flat int32 array in
  row order (with ``accepted_counts`` and ``new_token_offsets``), not a list of
  per-row lists;
- on a step without verify rows (prompts only), the result has only the plain
  keys; the bridge reads it as one token per row (`one_token_per_row`).
The callback returns the raw counts: the length cut is the serve loop's. So
each request must report exactly its own ``max_tokens`` when two tokens come
back for every verify row.

Also checked: the list form of the host-side proposers' callback still works,
and a speculative server refuses the async loop with a logged line when the
callback carries ``launch``/``collect`` (the plain callback does).

A real ``_tnd_server.Server`` on a free port with the tokenizer fixture; stub
callbacks, no model, no GPU, no torch:
``PYTHONPATH=<build dir> python3 tests/test_serve_spec_bridge_arrays.py``.
"""
import json
import os
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

import numpy as np

try:
    from tnd import _tnd_server  # type: ignore
except ImportError:
    import _tnd_server  # type: ignore

TOKENIZER_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "fixtures", "tokenizer")


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _plain(batch, n):
    return {"req_ids": np.asarray(batch["req_ids"][:n], dtype=np.uint64),
            "tokens": np.full(n, 100, dtype=np.int32),
            "finished": np.zeros(n, dtype=bool)}


def make_cb(form, seen):
    """A callback that returns two tokens for every verify row, no length cut.
    ``form``: "array" (flat int32), "list" (per-row lists) or "plain" (never
    any ragged key)."""

    def forward_cb(batch, sp_dict, output_token_ids):
        n = int(batch["num_reqs"])
        out = _plain(batch, n)
        spec_k = np.asarray(batch.get("spec_k", np.zeros(n, np.int32)))[:n]
        seen.append(int((spec_k > 0).sum()))
        if form == "plain" or not (spec_k > 0).any():
            return out
        acc = np.where(spec_k > 0, 2, 1).astype(np.int32)
        off = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(acc, out=off[1:])
        out["accepted_counts"] = acc
        out["new_token_offsets"] = off
        if form == "array":
            out["emitted_token_ids"] = np.full(int(off[-1]), 100, dtype=np.int32)
        else:
            out["emitted_token_ids"] = [[100] * int(a) for a in acc]
        return out

    forward_cb.launch = lambda batch, sp, slot: None
    forward_cb.collect = lambda slot: {}
    return forward_cb


class _Server:
    def __init__(self, form):
        self.seen = []
        self.port = _free_port()
        err = tempfile.TemporaryFile()
        saved = os.dup(2)
        os.dup2(err.fileno(), 2)          # the C++ refusal line goes to fd 2
        try:
            self.server = _tnd_server.Server(
                model_dir=TOKENIZER_FIXTURE, model_id="m",
                forward_cb=make_cb(form, self.seen), host="127.0.0.1",
                port=self.port, num_blocks=512, block_size=16, max_num_seqs=4,
                max_num_tokens=4096, max_blocks_per_seq=256, num_spec_tokens=1)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        err.seek(0)
        self.stderr = err.read().decode(errors="replace")
        err.close()
        self.thread = threading.Thread(target=self.server.serve, daemon=True)
        self.thread.start()
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models",
                                       timeout=1).read()
                return
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(0.05)
        raise RuntimeError("server never bound its port")

    def stop(self):
        self.server.stop()
        self.thread.join(timeout=10)

    def complete(self, max_tokens):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/completions",
            data=json.dumps({"model": "m", "prompt": "hi", "max_tokens": max_tokens,
                             "temperature": 0}).encode(),
            headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def complete_together(self, limits):
        results = [None] * len(limits)

        def go(i):
            results[i] = self.complete(limits[i])
        threads = [threading.Thread(target=go, args=(i,)) for i in range(len(limits))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        return results


class SpecBridgeTest(unittest.TestCase):

    def _run(self, form, limits):
        srv = _Server(form)
        self.addCleanup(srv.stop)
        results = srv.complete_together(limits)
        self.assertGreater(sum(srv.seen), 0, "no verify row ran: the test proves nothing")
        return srv, results

    def _expect_limits(self, results, limits):
        for r, n in zip(results, limits):
            self.assertEqual(n, r["usage"]["completion_tokens"])
            self.assertEqual("length", r["choices"][0]["finish_reason"])

    def test_a_flat_array_and_each_request_stops_at_its_own_limit(self):
        limits = [6, 4]
        _, results = self._run("array", limits)
        self._expect_limits(results, limits)

    def test_the_list_form_still_works(self):
        limits = [5, 4]
        _, results = self._run("list", limits)
        self._expect_limits(results, limits)

    def test_a_result_without_ragged_keys_is_one_token_per_row(self):
        limits = [5, 3]
        _, results = self._run("plain", limits)
        self._expect_limits(results, limits)

    def test_the_async_loop_is_refused_with_a_logged_line(self):
        srv, _ = self._run("array", [2])
        self.assertIn("async serve loop REFUSED", srv.stderr)


if __name__ == "__main__":
    unittest.main()
