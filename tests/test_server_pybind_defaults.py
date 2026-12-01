"""The five sampling defaults survive the crossing into C++ with their values.

The C++ tests construct HttpServer by hand, so none of them notices a Server
that accepts ``default_top_p`` and ignores it, or one that writes two arguments
into each other's struct fields. Asserting that five names appear in the pybind
signature would not notice either.

The seam that does is the forward callback: the driver hands the cohort's
resolved sampling dict back into Python once per step. So this starts a real
server with five DISTINCT non-default values, posts a body naming none of them,
and reads what came back. Distinct is the point — identical values cannot detect
a swap.

GPU-free. Needs ``_tnd_server``, which is built only when pybind11 was present at
configure time; the import failing is a build problem, not a reason to skip.
"""
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request

import numpy as np

# Installed builds ship the module inside the package; a build tree also leaves a
# top-level copy. serve.py resolves it the same way round.
try:
    from tnd import _tnd_server  # type: ignore
except ImportError:
    import _tnd_server  # type: ignore

TOKENIZER_FIXTURE = "tests/fixtures/tokenizer"

# One per field, all different from each other and from the protocol default,
# so a swapped pair shows up as a wrong value rather than a passing test.
DEFAULTS = {
    "default_temperature": 0.61,
    "default_top_p": 0.62,
    "default_top_k": 63,
    "default_min_p": 0.64,
    "default_repetition_penalty": 1.65,
}
EXPECTED = {
    "temperature": 0.61,
    "top_p": 0.62,
    "top_k": 63,
    "min_p": 0.64,
    "repetition_penalty": 1.65,
}


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class PybindSamplingDefaults(unittest.TestCase):
    def setUp(self):
        self.seen = []
        self.port = _free_port()

        def forward_cb(batch, sp_dict, output_token_ids):
            # Copy: the bridge reuses one dict across steps and only rebuilds it
            # when the cohort flips, so holding the reference would read a dict
            # that may be rewritten under us.
            self.seen.append(dict(sp_dict))
            n = batch["num_reqs"]
            return {
                "req_ids": np.asarray(batch["req_ids"][:n], dtype=np.uint64),
                "tokens": np.full(n, 100, dtype=np.int32),
                "finished": np.ones(n, dtype=bool),
            }

        self.server = _tnd_server.Server(
            model_dir=TOKENIZER_FIXTURE,
            model_id="m",
            forward_cb=forward_cb,
            host="127.0.0.1",
            port=self.port,
            num_blocks=256,
            block_size=16,
            max_num_seqs=4,
            max_num_tokens=4096,
            # The fixture tokenizer expands even a short prompt to 512 tokens,
            # so a small per-sequence block budget rejects the request before
            # any forward runs.
            max_blocks_per_seq=256,
            **DEFAULTS,
        )
        self.thread = threading.Thread(target=self.server.serve, daemon=True)
        self.thread.start()
        self.addCleanup(self._shutdown)
        self._wait_until_serving()

    def _shutdown(self):
        self.server.stop()
        self.thread.join(timeout=10)

    def _wait_until_serving(self):
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/v1/models", timeout=1).read()
                return
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(0.05)
        self.fail("server never bound its port")

    def _post_completion(self, body):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/completions",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def test_every_field_arrives_with_its_own_value(self):
        # Names none of the five, so every one must come from the constructor.
        self._post_completion({"model": "m", "prompt": "hi", "max_tokens": 1})
        self.assertTrue(self.seen, "the forward callback never ran")
        sp = self.seen[0]
        for key, value in EXPECTED.items():
            self.assertAlmostEqual(
                sp[key], value, places=5,
                msg=f"{key} did not arrive as {value} — check for an ignored "
                    f"or swapped constructor argument",
            )

    def test_an_explicit_request_value_still_wins(self):
        self._post_completion({"model": "m", "prompt": "hi", "max_tokens": 1,
                               "temperature": 1.0})
        self.assertTrue(self.seen)
        self.assertAlmostEqual(self.seen[0]["temperature"], 1.0, places=5)
        # The other four still come from the constructor: fields resolve one by
        # one, so naming temperature shields nothing else.
        self.assertAlmostEqual(self.seen[0]["top_p"], 0.62, places=5)


class ProtocolDefaultsWhenNoneAreGiven(unittest.TestCase):
    """Omitting every new argument must be byte-for-byte today's behaviour."""

    def test_constructor_without_defaults_serves_protocol_constants(self):
        seen = []
        port = _free_port()

        def forward_cb(batch, sp_dict, output_token_ids):
            seen.append(dict(sp_dict))
            n = batch["num_reqs"]
            return {
                "req_ids": np.asarray(batch["req_ids"][:n], dtype=np.uint64),
                "tokens": np.full(n, 100, dtype=np.int32),
                "finished": np.ones(n, dtype=bool),
            }

        server = _tnd_server.Server(
            model_dir=TOKENIZER_FIXTURE, model_id="m", forward_cb=forward_cb,
            host="127.0.0.1", port=port, num_blocks=256, block_size=16,
            max_num_seqs=4, max_num_tokens=4096, max_blocks_per_seq=256,
        )
        thread = threading.Thread(target=server.serve, daemon=True)
        thread.start()
        self.addCleanup(lambda: (server.stop(), thread.join(timeout=10)))

        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/v1/models", timeout=1).read()
                break
            except (urllib.error.URLError, ConnectionError, OSError):
                time.sleep(0.05)
        else:
            self.fail("server never bound its port")

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps({"model": "m", "prompt": "hi",
                             "max_tokens": 1}).encode(),
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()

        self.assertTrue(seen)
        sp = seen[0]
        self.assertAlmostEqual(sp["temperature"], 1.0, places=5)
        self.assertAlmostEqual(sp["top_p"], 1.0, places=5)
        self.assertEqual(sp["top_k"], -1)
        self.assertAlmostEqual(sp["min_p"], 0.0, places=5)
        self.assertAlmostEqual(sp["repetition_penalty"], 1.0, places=5)



class ExplicitCapAboveThePool(unittest.TestCase):
    """C1: ``max_blocks_per_seq_explicit`` and ``kv_capacity_blocks`` reach
    ``ServeConfig``. An operator's cap above the whole KV pool makes ``serve()`` raise
    before the port opens; the same cap marked derived serves."""

    def _server(self, explicit, capacity=0):
        def forward_cb(batch, sp_dict, output_token_ids):
            n = batch["num_reqs"]
            return {"req_ids": np.asarray(batch["req_ids"][:n], dtype=np.uint64),
                    "tokens": np.full(n, 100, dtype=np.int32),
                    "finished": np.ones(n, dtype=bool)}
        return _tnd_server.Server(
            model_dir=TOKENIZER_FIXTURE, model_id="m", forward_cb=forward_cb,
            host="127.0.0.1", port=_free_port(), num_blocks=16, block_size=16,
            max_num_seqs=4, max_num_tokens=4096, max_blocks_per_seq=32,
            kv_capacity_blocks=capacity, max_blocks_per_seq_explicit=explicit)

    def test_serve_refuses_an_explicit_cap_above_the_pool(self):
        server = self._server(explicit=True)
        with self.assertRaisesRegex(ValueError, "--max-blocks-per-seq 32"):
            server.serve()
        server.stop()

    def test_reserved_capacity_and_a_derived_cap_pass_the_check(self):
        for explicit, capacity in ((True, 64), (False, 0)):
            server = self._server(explicit=explicit, capacity=capacity)
            thread = threading.Thread(target=server.serve, daemon=True)
            thread.start()
            time.sleep(0.3)
            self.assertTrue(thread.is_alive(), (explicit, capacity))
            server.stop()
            thread.join(timeout=10)

if __name__ == "__main__":
    unittest.main()
