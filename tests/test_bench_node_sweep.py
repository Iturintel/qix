"""Sweep mode in scripts/bench-node.sh (section 6s), run against a fake server.

The real sweep block is sliced out of bench-node.sh and executed in bash. A
python http.server stands in for the engine: it answers /v1/models and
/v1/chat/completions, and can be told to exit when it sees one concurrency.
A small fake client stands in for benchmarks/bench_engine_matrix.py: it sends
one request, then writes a cell JSON that copies BENCH_META_JSON under "meta",
the same contract the real client follows. No GPU, no engine, no network.

What is proved:
  * every planned cell is measured, each to its own file, plus meta/manifest;
  * a failing cell gets a sentinel and the sweep goes on;
  * a server that dies mid-sweep stops that engine's sweep with a sentinel;
  * a server that is alive but answers nothing stops it too ("server hung");
  * a cell whose client exits 0 with completed < n marks the sweep failed;
  * every cell sends a different prompt salt, so no cell reuses another's
    prefix cache on the one live server;
  * the cell timeout grows with ceil(n/c), so c=1 x 512 is not killed at 1500s;
  * the venv version guard says yes only to the exact version.
"""
from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BENCH = os.path.join(_REPO, "scripts", "bench-node.sh")

with open(_BENCH) as _fh:
    _TEXT = _fh.read()
_SWEEP_BLOCK = _TEXT[_TEXT.index("# ---------- 6s. SWEEP MODE"):
                     _TEXT.index("# ---------- end of 6s ----------")]


def _function(name: str) -> str:
    """`name() {` up to the first column-0 `}` in the real script."""
    start = _TEXT.index(f"{name}() {{")
    return _TEXT[start:_TEXT.index("\n}\n", start) + 3]


FAKE = r'''
import json, os, sys, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if sys.argv[1] == "server":
    port, die_c = int(sys.argv[2]), sys.argv[3]
    hung = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"object": "list", "data": [{"id": "fake"}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if str(req.get("concurrency")) == die_c:
                os._exit(1)  # the engine crashes on this cell
            if str(req.get("concurrency")) == os.environ.get("HANG_C"):
                hung.append(1)  # from this cell on, nothing is answered
            if hung:
                time.sleep(600)
            self._send({"choices": [{"message": {"content": "ok"}}],
                        "usage": {"completion_tokens": 1}})

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
else:  # client: python fake.py client <port> <c> <n> <out>
    port, c, n, out = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    if str(c) == os.environ.get("FAIL_C"):
        sys.exit(3)  # this cell's client fails; the server stays up
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({"model": "fake", "concurrency": c,
                         "messages": [{"role": "user", "content": "hi"}]}).encode(),
        headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=3).read()
    meta = json.load(open(os.environ["BENCH_META_JSON"]))
    done = 0 if str(c) == os.environ.get("ZERO_C") else n  # every request errored, rc 0
    json.dump({"engine": "fake", "concurrency": c, "num_requests": n,
               "completed": done, "errors": n - done, "gen_tok_s": 1.0,
               "salt": os.environ.get("BENCH_PROMPT_SALT"), "meta": meta},
              open(out, "w"))
'''

DRIVER = r'''
set -euo pipefail
export PATH="$SHIM_DIR:$PATH"
SWEEP_BLOCK_HERE
_engine_family() { echo ""; }
_server_dead() {
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then SERVER_DIED=true; return 0; fi
  return 1
}
_bench_once() {
  timeout "$MEASURE_TIMEOUT_S" python3 "$FAKE" client "$PORT" "$CONCURRENCY" "$NUM_REQUESTS" "$1"
}
python3 "$FAKE" server "$PORT" "${DIE_C:-none}" &
SERVER_PID=$!
for _ in $(seq 1 100); do
  python3 -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models', timeout=1)" \
    2>/dev/null && break
  sleep 0.1
done
engine=vllm; pub=vllm; RESULT_KIND=versus; SERVER_DIED=false; BENCH_FAILED=false
_sweep_engine || BENCH_FAILED=true
echo "BENCH_FAILED=$BENCH_FAILED SERVER_DIED=$SERVER_DIED"
kill "$SERVER_PID" 2>/dev/null || true
'''


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SweepLoopTest(unittest.TestCase):
    def _sweep(self, **env):
        tmp = tempfile.mkdtemp()
        fake = os.path.join(tmp, "fake.py")
        with open(fake, "w") as fh:
            fh.write(FAKE)
        shim_dir = os.path.join(tmp, "bin")
        os.mkdir(shim_dir)
        # macOS has no coreutils `timeout`; perl's alarm is the same contract.
        shim = os.path.join(shim_dir, "timeout")
        with open(shim, "w") as fh:
            fh.write("#!/bin/sh\nt=$1; shift\nexec perl -e 'alarm shift; exec @ARGV' \"$t\" \"$@\"\n")
        os.chmod(shim, os.stat(shim).st_mode | stat.S_IEXEC)
        full_env = dict(os.environ, FAKE=fake, SHIM_DIR=shim_dir,
                        PORT=str(_free_port()), CONCURRENCY_LIST="1 2 16 32",
                        CONCURRENCY="32", NUM_REQUESTS="4",
                        LONG_NUM_REQUESTS="8", LONG_RUN_MIN_CONC="16",
                        MEASURE_TIMEOUT_S="60", MODEL="fake/model",
                        DTYPE="bfloat16", GIT_SHA="abc123", **env)
        proc = subprocess.run(
            ["bash", "-c", DRIVER.replace("SWEEP_BLOCK_HERE", _SWEEP_BLOCK)],
            cwd=tmp, env=full_env, capture_output=True, text=True, timeout=120)
        sweep = os.path.join(tmp, "results", "sweep", "vllm")
        files = sorted(f for f in os.listdir(sweep) if f.startswith("c")) \
            if os.path.isdir(sweep) else []
        return tmp, sweep, files, proc

    @staticmethod
    def _load(path):
        with open(path) as fh:
            return json.load(fh)

    def test_every_cell_runs_to_its_own_file(self):
        tmp, sweep, files, proc = self._sweep()
        self.assertIn("BENCH_FAILED=false SERVER_DIED=false", proc.stdout, proc.stderr)
        self.assertEqual(files, ["c16_n4.json", "c16_n8.json", "c1_n4.json",
                                 "c2_n4.json", "c32_n4.json", "c32_n8.json"])
        cell = self._load(os.path.join(sweep, "c16_n8.json"))
        self.assertEqual((cell["concurrency"], cell["num_requests"]), (16, 8))
        self.assertEqual(cell["meta"]["git_sha"], "abc123")
        self.assertEqual(cell["meta"]["sweep_concurrency_list"], [1, 2, 16, 32])
        self.assertEqual(cell["meta"]["engine"], "vllm")
        manifest = self._load(os.path.join(tmp, "results", "sweep", "manifest.json"))
        self.assertEqual(manifest["engines"]["vllm"]["sweep_status"], "complete")
        self.assertIn("ended_at", manifest)
        # The acceptance pass reads the largest-concurrency NUM_REQUESTS cell.
        self.assertEqual(self._load(os.path.join(tmp, "results", "versus_vllm.json")),
                         self._load(os.path.join(sweep, "c32_n4.json")))
        salts = [self._load(os.path.join(sweep, f))["salt"] for f in files]
        self.assertEqual(len(set(salts)), len(files), salts)  # c16_n4 != c16_n8 too
        self.assertTrue(all(salts), salts)

    def test_a_cell_that_completed_nothing_marks_the_sweep_failed(self):
        tmp, sweep, files, proc = self._sweep(ZERO_C="2")
        self.assertIn("BENCH_FAILED=true SERVER_DIED=false", proc.stdout, proc.stderr)
        self.assertEqual(len(files), 6, files)  # the server answered the probe: go on
        zero = self._load(os.path.join(sweep, "c2_n4.json"))
        self.assertEqual((zero["completed"], zero["errors"]), (0, 4))
        manifest = self._load(os.path.join(tmp, "results", "sweep", "manifest.json"))
        self.assertEqual(manifest["engines"]["vllm"]["sweep_status"], "cells failed")

    def test_a_hung_server_stops_the_sweep(self):
        tmp, sweep, files, proc = self._sweep(HANG_C="16", SWEEP_PROBE_S="2")
        self.assertIn("BENCH_FAILED=true SERVER_DIED=true", proc.stdout, proc.stderr)
        self.assertEqual(files, ["c16_n4.json", "c1_n4.json", "c2_n4.json"])
        hung = self._load(os.path.join(sweep, "c16_n4.json"))
        self.assertTrue(hung["failed"])
        self.assertIn("got no answer in 2s", hung["failure_reason"])
        manifest = self._load(os.path.join(tmp, "results", "sweep", "manifest.json"))
        self.assertEqual(manifest["engines"]["vllm"]["sweep_status"], "server hung")

    def test_a_failed_cell_is_recorded_and_the_sweep_goes_on(self):
        tmp, sweep, files, proc = self._sweep(FAIL_C="2")
        self.assertIn("BENCH_FAILED=true SERVER_DIED=false", proc.stdout, proc.stderr)
        self.assertEqual(len(files), 6, files)
        bad = self._load(os.path.join(sweep, "c2_n4.json"))
        self.assertTrue(bad["failed"])
        self.assertIn("client rc=3", bad["failure_reason"])
        self.assertEqual((bad["completed"], bad["errors"]), (0, 4))
        self.assertEqual(bad["meta"]["model"], "fake/model")
        self.assertFalse(self._load(os.path.join(sweep, "c32_n8.json")).get("failed", False))
        manifest = self._load(os.path.join(tmp, "results", "sweep", "manifest.json"))
        self.assertEqual(manifest["engines"]["vllm"]["sweep_status"], "cells failed")

    def test_a_dead_server_stops_the_sweep(self):
        tmp, sweep, files, proc = self._sweep(DIE_C="16")
        self.assertIn("BENCH_FAILED=true SERVER_DIED=true", proc.stdout, proc.stderr)
        self.assertEqual(files, ["c16_n4.json", "c1_n4.json", "c2_n4.json"])
        died = self._load(os.path.join(sweep, "c16_n4.json"))
        self.assertTrue(died["failed"])
        self.assertIn("died during this cell", died["failure_reason"])
        manifest = self._load(os.path.join(tmp, "results", "sweep", "manifest.json"))
        self.assertEqual(manifest["engines"]["vllm"]["sweep_status"], "server died")
        self.assertFalse(os.path.exists(os.path.join(tmp, "results", "versus_vllm.json")))


class SweepBudgetTest(unittest.TestCase):
    def _budget(self, c, n):
        script = (_function("_sweep_budget_s")
                  + f"\nMEASURE_TIMEOUT_S=1500 SWEEP_REQ_FLOOR_S=20 _sweep_budget_s {c} {n}\n")
        return int(subprocess.run(["bash", "-c", script], capture_output=True,
                                  text=True, check=True).stdout)

    def test_slow_cells_get_a_longer_timeout(self):
        self.assertEqual(self._budget(1, 512), 10240)
        self.assertEqual(self._budget(512, 2048), 1500)  # floor = the default


class VenvVersionGuardTest(unittest.TestCase):
    def test_only_the_exact_version_is_reused(self):
        import importlib.metadata as md
        with tempfile.TemporaryDirectory() as venv:
            os.mkdir(os.path.join(venv, "bin"))
            os.symlink(sys.executable, os.path.join(venv, "bin", "python"))
            have = md.version("pip")
            script = _function("_venv_has") + textwrap.dedent(f"""
                _venv_has "{venv}" pip "{have}" && echo SAME
                _venv_has "{venv}" pip "0.0.1" || echo OTHER
                _venv_has "{venv}" pip "" || echo EMPTY
            """)
            out = subprocess.run(["bash", "-c", script], capture_output=True,
                                 text=True).stdout.split()
        self.assertEqual(out, ["SAME", "OTHER", "EMPTY"])


class EveryEngineGetsTheCapTest(unittest.TestCase):
    """A launch line added without its cap flag would make the cap unequal."""

    def test_each_launch_line_carries_its_family_flag(self):
        lines = [ln for ln in _TEXT.splitlines() if not ln.lstrip().startswith("#")]
        checks = {  # a token only launch lines carry -> the flag they need
            "--max-model-len $MAX_MODEL_LEN": "$VLLM_SEQS_FLAG",
            "--context-length $MAX_MODEL_LEN": "$SGLANG_SEQS_FLAG",
            "exec tnd-trtllm-launch --": "$TRT_SEQS_FLAG",
            "--max-blocks-per-seq $TND_MAX_BLOCKS_PER_SEQ":
                "--max-num-seqs ${MAX_NUM_SEQS:-$CONCURRENCY}",
        }
        for marker, flag in checks.items():
            launch = [ln for ln in lines if marker in ln]
            self.assertTrue(launch, marker)
            for ln in launch:
                self.assertIn(flag, ln, ln.strip()[:120])


if __name__ == "__main__":
    unittest.main()
