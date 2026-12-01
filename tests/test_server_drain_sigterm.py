"""A rank that gets SIGTERM mid-stream finishes the stream, then exits 0.

The graceful-drain done-criterion, end to end on one process: the real `_tnd_server.Server`
(HTTP server, serve loop, pybind `drain`), a stub forward callback, and the shutdown
helper `tnd.serve.drain_then_stop` behind a real signal handler. The child process is
this file run with `--child <port>`; the parent opens a stream, sends SIGTERM once the
first bytes arrived, and reads the rest.

GPU-free. Needs `_tnd_server`, which is built only when pybind11 was present at
configure time; the import failing is a build problem, not a reason to skip.
"""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# `tnd` from python/ and `_tnd_server` from the build tree, so the file runs alone with no PYTHONPATH. The build
# dir is TND_BUILD_DIR (scripts/core_set.py sets it), else the first of build-core/ (core_set.py local) and build/.
sys.path.insert(0, os.path.join(_REPO, "python"))
_BUILD_DIR = os.environ.get("TND_BUILD_DIR") or next(
    (d for d in (os.path.join(_REPO, "build-core"), os.path.join(_REPO, "build")) if os.path.isdir(d)), "")
if _BUILD_DIR:
    sys.path.append(_BUILD_DIR)

TOKENIZER_FIXTURE = os.path.join(_REPO, "tests", "fixtures", "tokenizer")
TOKENS = 12          # the stub finishes every request after this many tokens
STEP_SLEEP_S = 0.05  # 12 tokens = 0.6 s: SIGTERM lands mid-stream


def _child(port: int) -> int:
    import numpy as np

    try:
        from tnd import _tnd_server  # type: ignore
    except ImportError:
        import _tnd_server  # type: ignore
    from tnd.serve import drain_then_stop

    produced: dict = {}

    def forward_cb(batch, sp_dict, output_token_ids):
        time.sleep(STEP_SLEEP_S)
        n = batch["num_reqs"]
        ids = [int(r) for r in batch["req_ids"][:n]]
        fin = np.zeros(n, dtype=bool)
        for i, rid in enumerate(ids):
            produced[rid] = produced.get(rid, 0) + 1
            fin[i] = produced[rid] >= TOKENS
        return {
            "req_ids": np.asarray(ids, dtype=np.uint64),
            "tokens": np.full(n, 100, dtype=np.int32),
            "finished": fin,
        }

    server = _tnd_server.Server(
        model_dir=TOKENIZER_FIXTURE, model_id="m", forward_cb=forward_cb,
        host="127.0.0.1", port=port, num_blocks=256, block_size=16,
        max_num_seqs=4, max_num_tokens=4096, max_blocks_per_seq=256)

    # The same shape as python/tnd/serve.py: serve() on a second thread, the main
    # thread waits for the signal.
    shutdown = threading.Event()
    received: dict = {}

    def _handler(signum, _frame):
        received["sig"] = signum
        shutdown.set()

    signal.signal(signal.SIGTERM, _handler)
    thread = threading.Thread(target=server.serve, daemon=False)
    thread.start()
    while not shutdown.wait(timeout=1.0):
        pass
    result = drain_then_stop(server, received.get("sig"))
    thread.join(timeout=30)
    print("DRAIN_RESULT " + json.dumps(result), flush=True)
    return 0


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _health(port: int) -> int:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_sigterm_mid_stream_lets_the_stream_finish():
    port = _free_port()
    child = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "--child", str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 120
        while True:
            assert child.poll() is None, child.stderr.read()
            try:
                if _health(port) == 200:
                    break
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            assert time.time() < deadline, "the server never bound its port"
            time.sleep(0.05)

        body = json.dumps({"model": "m", "prompt": "hi", "max_tokens": 64,
                           "stream": True,
                           "stream_options": {"include_usage": True}}).encode()
        sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        sock.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                     b"Content-Type: application/json\r\nContent-Length: "
                     + str(len(body)).encode() + b"\r\n\r\n" + body)
        text = sock.recv(4096)                      # the stream is flowing
        assert text and b"[DONE]" not in text
        child.send_signal(signal.SIGTERM)

        # While it drains, the rank is not ready and takes nothing new.
        saw_503 = False
        t_end = time.time() + 5
        while time.time() < t_end and not saw_503:
            try:
                saw_503 = _health(port) == 503
            except (urllib.error.URLError, ConnectionError, OSError):
                break                               # already stopped
        while b"\r\n0\r\n\r\n" not in text:
            chunk = sock.recv(4096)
            if not chunk:
                break
            text += chunk
        sock.close()

        out, err = child.communicate(timeout=60)
        assert child.returncode == 0, err
        assert b"data: [DONE]" in text, text
        assert b"\r\n0\r\n\r\n" in text, "the chunked body was cut"
        frames = [json.loads(line[6:]) for line in text.decode().split("\r\n")
                  if line.startswith("data: {")]
        finals = [f for f in frames if f["choices"] and f["choices"][0].get("finish_reason")]
        assert len(finals) == 1 and finals[0]["choices"][0]["finish_reason"] == "stop", frames
        # Every token was generated and accounted for. The stub's token decodes to
        # no visible text with the fixture tokenizer, so the count is read from the
        # usage frame, which the server sends after the final chunk.
        usage = [f["usage"] for f in frames if f.get("usage")]
        assert len(usage) == 1 and usage[0]["completion_tokens"] == TOKENS, frames
        assert saw_503, "/health never answered 503 during the drain"
        line = [ln for ln in out.splitlines() if ln.startswith("DRAIN_RESULT ")]
        began, drained, waited_s, left = json.loads(line[0][len("DRAIN_RESULT "):])
        assert began and drained and left == 0
        assert waited_s < 10.0, waited_s            # under the derived cap
        assert waited_s > STEP_SLEEP_S, waited_s    # the stream was still open at SIGTERM
        assert "shutdown drain: on SIGTERM this rank finishes in-flight requests" in err
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--child":
    sys.exit(_child(int(sys.argv[2])))
