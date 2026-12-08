"""The qix Linux package (deploy/packages/): the service's settings-to-flags step and the package's file list.

No GPU, no torch, no nfpm: the settings logic runs from deploy/packages/qix-service.py, the split runs
deploy/packages/split-bundle.py on the stand-in bundle, and the package checks read the nfpm configs as text.
deploy/packages/smoke-test.sh builds and installs the real packages.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1] / "deploy" / "packages"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, PKG / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _service():
    return _load("qix_service", "qix-service.py")


def test_settings_become_flags_and_command_line_flags_win():
    svc = _service()
    env = {"QIX_MODEL": "Qwen/Qwen2.5-7B-Instruct", "QIX_HOST": "0.0.0.0", "QIX_PORT": "9000",
           "QIX_ARGS": "--trust-remote-code --dtype 'bfloat16'", "HF_TOKEN": "t", "QIX_CACHE_DIR": "/c"}
    args = svc.build_args(env, ["--port", "9100"])
    assert args == ["--model", "Qwen/Qwen2.5-7B-Instruct", "--host", "0.0.0.0", "--port", "9000",
                    "--trust-remote-code", "--dtype", "bfloat16", "--port", "9100"]
    # argparse keeps the last value, so the command-line --port (9100) is the one qix-serve uses.
    assert args[len(args) - 1 - args[::-1].index("--port") + 1] == "9100"
    child = svc.child_env(env)
    assert "QIX_MODEL" not in child and "QIX_ARGS" not in child and "QIX_PORT" not in child
    assert child["HF_TOKEN"] == "t" and child["QIX_CACHE_DIR"] == "/c"


@pytest.mark.parametrize("env, argv, needle", [
    ({}, [], "QIX_MODEL is not set"),
    ({"QIX_MODEL": "  "}, [], "QIX_MODEL is not set"),
    ({"QIX_MODEL": "m", "QIX_PORT": "80a"}, [], "not a port number"),
    ({"QIX_MODEL": "m", "QIX_PORT": "70000"}, [], "not a port number"),
    ({"QIX_MODEL": "m", "QIX_ARGS": "--x 'unclosed"}, [], "cannot be split"),
])
def test_bad_settings_exit_78_with_the_setting_named(env, argv, needle, monkeypatch, capsys):
    svc = _service()
    for key in svc.TRANSLATED:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert svc.main(argv) == svc.EX_CONFIG == 78
    assert needle in capsys.readouterr().err


@pytest.mark.parametrize("env, argv, want", [
    ({}, ["--model=local/dir"], ["--model=local/dir"]),
    ({"QIX_ARGS": "--model Qwen/X"}, [], ["--model", "Qwen/X"]),
])
def test_model_from_the_command_line_or_qix_args_is_enough(env, argv, want):
    assert _service().build_args(env, argv) == want


def test_cache_dir_sets_the_cache_folders_the_engine_reads_without_overriding():
    child = _service().child_env({"QIX_CACHE_DIR": "/var/lib/qix/qix", "TRITON_CACHE_DIR": "/mine"})
    assert child["QIX_CACHE_DIR"] == "/var/lib/qix/qix"
    assert child["TND_STARTUP_CACHE_DIR"] == "/var/lib/qix/qix/startup"
    assert child["FLASHINFER_WORKSPACE_BASE"] == "/var/lib/qix/qix/flashinfer"
    assert child["TORCHINDUCTOR_CACHE_DIR"] == "/var/lib/qix/qix/inductor"
    assert child["TRITON_CACHE_DIR"] == "/mine"
    assert "TND_STARTUP_CACHE_DIR" not in _service().child_env({})


def test_split_gives_every_file_one_package_and_qix_exact_dependencies(tmp_path):
    build = tmp_path / "build"
    subprocess.run(["bash", str(PKG / "build-bundle.sh"), "--fake", str(build / "qix")], check=True,
                   capture_output=True)
    env = dict(os.environ, QIX_VERSION="0.1.0", QIX_PRERELEASE="rc1")
    split = _load("split_bundle", "split-bundle.py")
    for d in (build / "qix" / "venv").rglob("*"):   # `uv venv` makes these 0775; the split recreates them 0755
        if d.is_dir():
            d.chmod(0o775)
    old = dict(os.environ)
    os.environ.update(env)
    try:
        assert split.main([str(build)]) == 0
    finally:
        os.environ.clear()
        os.environ.update(old)
    site = "venv/lib/python3.12/site-packages"
    owners = {}
    for top in sorted(p for p in build.iterdir() if p.is_dir()):
        for f in top.rglob("*"):
            if not f.is_dir():
                owners.setdefault(str(f.relative_to(top)), []).append(top.name)
    assert all(len(v) == 1 for v in owners.values()), owners
    modes = {}                                        # rpm refuses a shared directory whose mode differs
    for top in sorted(p for p in build.iterdir() if p.is_dir()):
        for d in [top, *(p for p in top.rglob("*") if p.is_dir())]:
            modes.setdefault(str(d.relative_to(top)), set()).add(d.stat().st_mode & 0o7777)
    assert all(m == {0o755} for m in modes.values()), {k: v for k, v in modes.items() if v != {0o755}}
    assert owners[f"{site}/nvidia/__init__.py"] == ["qix-runtime-cu12-torch"]  # claimed by two, owned by one
    assert owners[f"{site}/nvidia/cudnn/lib/libcudnn.so.9"] == ["qix-runtime-cu12-dnn"]
    assert owners[f"{site}/flashinfer_jit_cache/__init__.py"] == ["qix-flashinfer-cu12"]
    assert owners[f"{site}/requests/__init__.py"] == ["qix"]
    base = (build / "qix.nfpm.yaml").read_text()
    assert "      - qix-runtime-cu12-dnn (= 0.1.0~rc1-1)" in base and "      - qix-runtime-cu12-dnn = 0.1.0~rc1-1" in base
    assert "# @runtime-depends-deb@" not in base and "# @runtime-depends-rpm@" not in base
    for cfg in build.glob("qix-*.nfpm.yaml"):
        assert re.findall(r"^\s+dst: (\S+)$", cfg.read_text(), re.M) == ["/opt/qix"], cfg.name


def test_package_paths_never_touch_the_licensed_package():
    text = (PKG / "nfpm.yaml").read_text()
    assert re.search(r"^name: qix$", text, re.M)
    dsts = re.findall(r"^\s+dst: (\S+)$", text, re.M)
    assert dsts, "nfpm.yaml lists no installed paths"
    # The licensed tensor-native-driver package installs /opt/tnd, /usr/bin/tnd-*, /etc/tnd-server and the
    # tnd-server units (debian/rules).
    for dst in dsts:
        assert dst == "/opt/qix" or dst.startswith(("/opt/qix/", "/etc/qix", "/usr/bin/qix")) \
            or dst == "/usr/lib/systemd/system/qix.service", dst
    assert not re.search(r"^\s*(conflicts|replaces|provides):", text, re.M)


def test_settings_file_is_never_overwritten_and_service_never_autostarts():
    text = (PKG / "nfpm.yaml").read_text()
    block = re.search(r"- src: \./qix\.env\n((?:\s{4}.*\n)+)", text).group(1)
    assert "dst: /etc/qix/qix.env" in block and "type: config|noreplace" in block
    post = (PKG / "scripts" / "postinstall.sh").read_text()
    # Every systemctl command the script runs (the install hint it prints is not a command).
    run = re.findall(r"^\s*systemctl ([\w-]+)", post, re.M)
    assert run == ["daemon-reload", "try-restart"], run  # try-restart touches only a service already running


INDEX_PAGE = "".join(
    f'<a href="flashinfer_jit_cache-{v}%2Bcu128-cp39-abi3-manylinux_2_28_x86_64.whl">'
    f"flashinfer_jit_cache-{v}+cu128-cp39-abi3-manylinux_2_28_x86_64.whl</a>\n"
    for v in ("0.6.13", "0.6.17", "0.6.18.post1", "0.7.0", "0.7.6", "0.10.1", "1.0.0")
)


def test_bundle_never_takes_flashinfer_0_7(tmp_path):
    """build-bundle.sh's fallback takes the newest kernel cache on the index, but never 0.7 or later
    (no GPU run has measured 0.7). jit-cache-version.py is the one place that decides."""
    page = tmp_path / "index.html"
    page.write_text(INDEX_PAGE)
    pick = str(PKG / "jit-cache-version.py")
    newest = subprocess.run(["python3", "-I", pick, "newest", page.as_uri()], check=True, capture_output=True,
                            text=True).stdout.strip()
    assert newest == "0.6.18.post1"
    page.write_text(INDEX_PAGE.replace("0.6.", "9.9."))  # nothing below 0.7 left
    assert subprocess.run(["python3", "-I", pick, "newest", page.as_uri()], check=True, capture_output=True,
                          text=True).stdout.strip() == ""
    for version, ok in (("0.6.17", True), ("0.6.18.post1", True), ("0.7.0", False), ("0.7.6", False),
                        ("0.10.1", False), ("1.0.0", False)):
        assert (subprocess.run(["python3", "-I", pick, "allowed", version]).returncode == 0) is ok, version


def test_build_bundle_asks_the_ceiling_on_every_path():
    """The wheel's own version and the fallback both go through jit-cache-version.py, and a 0.7 that cannot be
    replaced stops the build instead of shipping."""
    text = (PKG / "build-bundle.sh").read_text()
    assert text.count('"$pick" allowed "$fi_version"') == 2
    assert '"$pick" newest "$flashinfer_index/flashinfer-jit-cache/"' in text
    assert "FlashInfer 0.7 is not supported yet" in text
    assert "flashinfer_jit_cache-(" not in text  # no second copy of the index parser
