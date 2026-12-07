"""qix-firstboot, the boot script of the qix cloud images (deploy/cloud-images/).

Two contracts: which user-data lines become settings, and how each cloud's metadata service is asked for the
user-data. The second runs the real script against a local fake metadata service that answers only when the
request carries that cloud's header. No GPU, no docker, no network beyond 127.0.0.1.
"""

from __future__ import annotations

import base64
import http.server
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "cloud-images" / "files" / "qix-firstboot"

pytestmark = pytest.mark.skipif(shutil.which("sh") is None or shutil.which("curl") is None,
                                reason="needs sh and curl")


def run(args, stdin="", env=None):
    full = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), **(env or {})}
    return subprocess.run(["sh", str(SCRIPT), *args], input=stdin, capture_output=True, text=True,
                          env=full, timeout=60)


def test_parse_keeps_only_qix_and_hf_settings_and_never_prints_a_value():
    user_data = (
        "# qix settings\r\n"
        "QIX_MODEL=Qwen/Qwen2.5-7B-Instruct\r\n"
        "export QIX_PORT=9000\n"
        "  HF_TOKEN = \"hf_secret\"  \n"
        "QIX_ARGS=--max-num-seqs 64\n"
        "PATH=/evil\n"
        "QIX_HOST=0.0.0.0;reboot\n"
        "QIX_PORT=70000\n"
        "QIX_ARGS2=$(id)\n"
        "not a setting\n"
    )
    out = run(["parse"], user_data)
    assert out.returncode == 0
    assert out.stdout.splitlines() == [
        "QIX_MODEL=Qwen/Qwen2.5-7B-Instruct",
        "QIX_PORT=9000",
        "HF_TOKEN=hf_secret",
        "QIX_ARGS=--max-num-seqs 64",
    ]
    for key in ("PATH", "QIX_HOST", "QIX_PORT must be 1-65535", "QIX_ARGS2", "line 10"):
        assert key in out.stderr
    assert "hf_secret" not in out.stderr and "/evil" not in out.stderr

    # docker -p takes an IP literal only: localhost becomes 127.0.0.1, a host name is refused.
    assert run(["parse"], "QIX_HOST=localhost\n").stdout == "QIX_HOST=127.0.0.1\n"
    assert run(["parse"], "QIX_HOST=::1\n").stdout == "QIX_HOST=::1\n"
    for name in ("foo.example", "1.2.3.4.5", "10.0.0"):
        out = run(["parse"], f"QIX_HOST={name}\n")
        assert out.stdout == "" and "QIX_HOST must be an IPv4 or IPv6 address" in out.stderr

    assert run(["parse"], "#cloud-config\nwrite_files: []\n").returncode == 3
    assert run(["parse"], "#!/bin/bash\necho hi\n").returncode == 3


class _FakeMetadata(http.server.BaseHTTPRequestHandler):
    user_data = "QIX_MODEL=m/one\nQIX_HOST=0.0.0.0\nOTHER=x\n"

    def log_message(self, *args):
        pass

    def _send(self, code, body=""):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_PUT(self):  # AWS IMDSv2 session token
        if self.path == "/latest/api/token" and self.headers.get("X-aws-ec2-metadata-token-ttl-seconds"):
            return self._send(200, "tok123")
        return self._send(403)

    def do_GET(self):
        if self.path == "/latest/user-data" and self.headers.get("X-aws-ec2-metadata-token") == "tok123":
            return self._send(200, self.user_data)
        if (self.path == "/computeMetadata/v1/instance/attributes/user-data"
                and self.headers.get("Metadata-Flavor") == "Google"):
            return self._send(200, self.user_data)
        if (self.path.startswith("/metadata/instance/compute/userData?")
                and "format=text" in self.path and self.headers.get("Metadata") == "true"):
            return self._send(200, base64.b64encode(self.user_data.encode()).decode())
        return self._send(404)


@pytest.fixture()
def metadata():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeMetadata)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.mark.parametrize("cloud", ["aws", "google", "azure"])
def test_configure_reads_user_data_from_each_cloud_and_keeps_a_cloud_init_file(cloud, metadata, tmp_path):
    env = {"QIX_FIRSTBOOT_ETC": str(tmp_path), "QIX_FIRSTBOOT_CLOUD": cloud, "QIX_FIRSTBOOT_RUN": str(tmp_path / "run"),
           "QIX_FIRSTBOOT_METADATA": metadata, "QIX_FIRSTBOOT_TRIES": "1"}
    run_env = tmp_path / "run" / "qix.env"
    out = run(["configure"], env=env)
    assert out.returncode == 0, out.stdout + out.stderr
    written = (tmp_path / "qix.env").read_text().splitlines()
    assert written[0].startswith("# Written by qix-firstboot")
    assert written[1:] == ["QIX_MODEL=m/one", "QIX_HOST=0.0.0.0"]
    assert oct((tmp_path / "qix.env").stat().st_mode & 0o777) == "0o600"
    assert run_env.read_text().splitlines() == ["QIX_MODEL=m/one", "QIX_HOST=0.0.0.0"]
    assert oct(run_env.stat().st_mode & 0o777) == "0o600"
    assert "WARNING: qix has no authentication" in out.stdout

    # A file cloud-init wrote wins over the user-data, and a bad line in it stops the start.
    (tmp_path / "qix.env").write_text("QIX_MODEL=m/two\n")
    out = run(["configure"], env=env)
    assert out.returncode == 0 and "model m/two, listening on 127.0.0.1:8000" in out.stdout
    assert "WARNING" not in out.stdout
    # docker --env-file reads lines literally, so quotes, `export` and padding are normalised into /run/qix/qix.env.
    (tmp_path / "qix.env").write_text('QIX_MODEL="Qwen/Q"\nexport QIX_ARGS=--x 1\n QIX_PORT = 9000 \r\n'
                                      "QIX_HOST=localhost\n")
    out = run(["configure"], env=env)
    assert out.returncode == 0, out.stdout + out.stderr
    assert run_env.read_text().splitlines() == ["QIX_MODEL=Qwen/Q", "QIX_ARGS=--x 1", "QIX_PORT=9000",
                                                "QIX_HOST=127.0.0.1"]
    assert "model Qwen/Q, listening on 127.0.0.1:9000" in out.stdout and "WARNING" not in out.stdout
    (tmp_path / "qix.env").write_text("QIX_MODEL=m/two\nLD_PRELOAD=/x.so\n")
    out = run(["configure"], env=env)
    assert out.returncode == 1 and "LD_PRELOAD" in out.stdout and not run_env.exists()

    # No user-data and no file: qix does not start, and the console says so.
    (tmp_path / "qix.env").unlink()
    out = run(["configure"], env={**env, "QIX_FIRSTBOOT_METADATA": "http://127.0.0.1:1"})
    assert out.returncode == 1 and "no settings" in out.stdout

    # On Azure a #cloud-config sent as user data is never applied; the console says to use custom data.
    if cloud == "azure":
        _FakeMetadata.user_data = "#cloud-config\nwrite_files: []\n"
        try:
            out = run(["configure"], env=env)
        finally:
            _FakeMetadata.user_data = "QIX_MODEL=m/one\nQIX_HOST=0.0.0.0\nOTHER=x\n"
        assert out.returncode == 1 and "--custom-data" in out.stdout


def test_server_container_skips_the_entrypoint_doctor():
    # qix-firstboot doctor reports only; the entrypoint's own qix-doctor exits on a FAIL, so qix.service must skip it.
    unit = (SCRIPT.parent / "qix.service").read_text()
    start = unit.split("ExecStart=", 1)[1].split("\nExecStop=", 1)[0]
    assert "-e QIX_SKIP_DOCTOR=1" in start
    assert start.index("-e QIX_SKIP_DOCTOR=1") > start.index("--env-file")
