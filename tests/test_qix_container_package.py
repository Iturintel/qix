"""The qix container entrypoint (deploy/docker/entrypoint.sh) turns the settings into qix-serve flags.

The entrypoint runs under /bin/sh with stub `qix-serve` and `qix-doctor` commands on PATH; the stub server prints the
arguments it got, one per line. QIX_PYTHON points the QIX_ARGS splitter at this interpreter instead of the image's
/opt/qix/bin/python. No container, GPU or engine is needed.
"""
from __future__ import annotations

import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "deploy" / "docker" / "entrypoint.sh"


def _stub(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _run(tmp_path: Path, args, env_extra=None, doctor_rc=None):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    _stub(bin_dir, "qix-serve", 'for a in "$@"; do printf "%s\\n" "$a"; done\n'
                                'printf "HF_HOME=%s\\nXDG=%s\\nFI=%s\\nQIX_ARGS=%s\\n" "$HF_HOME" "$XDG_CACHE_HOME" '
                                '"$FLASHINFER_WORKSPACE_BASE" "${QIX_ARGS-<unset>}"\n')
    if doctor_rc is not None:
        _stub(bin_dir, "qix-doctor", f'echo "doctor-ran $*" >&2\nexit {doctor_rc}\n')
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "QIX_CACHE_DIR": str(tmp_path / "cache" / "qix"),
        "HF_HOME": str(tmp_path / "cache" / "hf"),
        "QIX_RUN_DIR": str(tmp_path),
        "QIX_PYTHON": sys.executable,
    }
    env.update(env_extra or {})
    return subprocess.run(["/bin/sh", str(ENTRYPOINT), *args], env=env, cwd=tmp_path, capture_output=True, text=True,
                          timeout=30)


def test_model_argument_and_contract_become_flags_and_command_line_wins(tmp_path):
    r = _run(tmp_path, ["Qwen/Qwen2.5-7B-Instruct", "--port", "9000", "--dtype", "bfloat16"],
             env_extra={"QIX_PORT": "8000", "QIX_ARGS": "--generation-config off --served-model-name 'my model'"})
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    argv = lines[: lines.index(next(x for x in lines if x.startswith("HF_HOME=")))]
    # The model and host come from the contract; --port came on the command line, so QIX_PORT is not added.
    assert argv == ["--model", "Qwen/Qwen2.5-7B-Instruct", "--host", "0.0.0.0",
                    "--generation-config", "off", "--served-model-name", "my model",
                    "--port", "9000", "--dtype", "bfloat16"]
    assert f"HF_HOME={tmp_path / 'cache' / 'hf'}" in lines
    assert f"XDG={tmp_path / 'cache' / 'qix'}" in lines
    # FlashInfer's JIT kernels (and the CuTe-DSL cache that follows them) land in the cache volume, not in $HOME.
    assert f"FI={tmp_path / 'cache' / 'qix' / 'flashinfer'}" in lines
    # QIX_ARGS is already in the argv; the server does not see it again.
    assert "QIX_ARGS=<unset>" in lines
    # The health check reads where the server listens.
    assert (tmp_path / "qix-listen").read_text().split() == ["127.0.0.1", "9000"]


def test_no_model_explains_and_doctor_failure_stops_the_start(tmp_path):
    r = _run(tmp_path, [], env_extra={"QIX_SKIP_DOCTOR": "1"})
    assert r.returncode == 64
    assert "no model given" in r.stderr and "QIX_MODEL" in r.stderr
    assert r.stdout == ""

    r = _run(tmp_path, [], env_extra={"QIX_MODEL": "gpt2"}, doctor_rc=1)
    assert r.returncode == 1
    assert "doctor-ran" in r.stderr and r.stdout == ""

    # Only exit 1 is a FAIL; a doctor that broke (any other code) is reported and the server still starts.
    r = _run(tmp_path, [], env_extra={"QIX_MODEL": "gpt2"}, doctor_rc=3)
    assert r.returncode == 0, r.stderr
    assert "doctor-ran --model gpt2" in r.stderr and "exit 3" in r.stderr
    assert r.stdout.splitlines()[:2] == ["--model", "gpt2"]

    # An image without qix-doctor skips the check and says so.
    (tmp_path / "bin" / "qix-doctor").unlink()
    r = _run(tmp_path, [], env_extra={"QIX_MODEL": "gpt2"})
    assert r.returncode == 0, r.stderr
    assert "qix-doctor is not in this image" in r.stderr

    r = _run(tmp_path, [], env_extra={"QIX_MODEL": "gpt2", "QIX_SKIP_DOCTOR": "1"}, doctor_rc=3)
    assert r.returncode == 0, r.stderr
    assert "doctor-ran" not in r.stderr
    assert r.stdout.splitlines()[:2] == ["--model", "gpt2"]


def test_qix_args_keeps_globs_and_empty_words(tmp_path):
    # The entrypoint runs in tmp_path, which holds files, so an expanded `*` would show up as their names.
    (tmp_path / "decoy-file").write_text("")
    r = _run(tmp_path, ["gpt2"], env_extra={"QIX_SKIP_DOCTOR": "1",
                                             "QIX_ARGS": "--chat-template * --x \"\" --y 'a b'"})
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    argv = lines[: lines.index(next(x for x in lines if x.startswith("HF_HOME=")))]
    assert argv[6:] == ["--chat-template", "*", "--x", "", "--y", "a b"]


def test_qix_args_follows_shell_word_rules(tmp_path):
    # Backslashes, quotes inside words and a single quote inside double quotes, as POSIX sh splits them.
    r = _run(tmp_path, ["gpt2"], env_extra={"QIX_SKIP_DOCTOR": "1",
                                             "QIX_ARGS": "--a b\\ c --t \"it's\" --j '{\"k\": 1}'"})
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    argv = lines[: lines.index(next(x for x in lines if x.startswith("HF_HOME=")))]
    assert argv[6:] == ["--a", "b c", "--t", "it's", "--j", '{"k": 1}']

    # An unmatched quote stops the start before the server runs.
    r = _run(tmp_path, ["gpt2"], env_extra={"QIX_SKIP_DOCTOR": "1", "QIX_ARGS": "--x 'open"})
    assert r.returncode == 2
    assert "could not be split" in r.stderr and r.stdout == ""


def test_unmatched_quote_prints_one_line_and_no_traceback(tmp_path):
    # shlex raises ValueError on an unmatched quote; the user sees one entrypoint line, not a Python traceback.
    # A newline inside QIX_ARGS does not break that line in two.
    for value in ("--x 'open", '--y "a b', "--x 'open\n--z 1"):
        r = _run(tmp_path, ["gpt2"], env_extra={"QIX_SKIP_DOCTOR": "1", "QIX_ARGS": value})
        assert r.returncode == 2
        assert r.stdout == ""
        assert "Traceback" not in r.stderr and "ValueError" not in r.stderr
        lines = r.stderr.splitlines()
        assert len(lines) == 1, r.stderr
        assert lines[0].startswith("qix-entrypoint: QIX_ARGS could not be split into words")
        assert "No closing quotation" in lines[0]


def test_blank_qix_args_adds_nothing(tmp_path):
    r = _run(tmp_path, ["gpt2"], env_extra={"QIX_SKIP_DOCTOR": "1", "QIX_ARGS": "   "})
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[: lines.index(next(x for x in lines if x.startswith("HF_HOME=")))] == \
        ["--model", "gpt2", "--host", "0.0.0.0", "--port", "8000"]


def test_cache_dir_flag_wins_over_qix_cache_dir(tmp_path):
    # qix-serve's --cache-dir beats QIX_CACHE_DIR, so the cache folders the entrypoint sets follow the flag too.
    r = _run(tmp_path, ["gpt2", "--cache-dir", str(tmp_path / "other")], env_extra={"QIX_SKIP_DOCTOR": "1"})
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert f"FI={tmp_path / 'other' / 'flashinfer'}" in lines
    assert (tmp_path / "other").is_dir()
    r = _run(tmp_path, ["gpt2", f"--cache-dir={tmp_path / 'third'}"], env_extra={"QIX_SKIP_DOCTOR": "1"})
    assert r.returncode == 0, r.stderr
    assert f"FI={tmp_path / 'third' / 'flashinfer'}" in r.stdout.splitlines()


def test_default_build_installs_iturai_qix_from_pypi_and_names_no_test_index():
    # Since 2026-12-05 the image installs iturai-qix from PyPI (QIX_VERSION pins a release, empty = newest);
    # wheels/ stays for CI and development builds; no TestPyPI / extra-index path is left.
    dockerfile = (ROOT / "deploy" / "docker" / "Dockerfile").read_text()
    assert 'spec="iturai-qix${QIX_VERSION:+==${QIX_VERSION}}"' in dockerfile
    assert "/wheels/*-" in dockerfile
    # The container workflow sits at one of two paths, depending on the tree; check whichever this tree has.
    workflow = ROOT / "oss" / "public-container.yml"
    if not workflow.exists():
        workflow = ROOT / ".github" / "workflows" / "container.yml"
    for path in (ROOT / "deploy" / "docker" / "Dockerfile", ROOT / "deploy" / "docker" / "README.md",
                 ROOT / "docs" / "user" / "container.md", workflow):
        text = path.read_text().lower()
        assert "test.pypi" not in text and "testpypi" not in text, path
        assert "pip_extra_index_url" not in text and "extra-index-url" not in text, path
