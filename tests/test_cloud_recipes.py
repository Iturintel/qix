"""The cloud recipes in deploy/recipes/ agree on the image, the port, the health route and the settings.

Each recipe is a different provider's format, so nothing else checks that they say the same thing. These tests
parse every recipe and check the shared contract, and run `bash -n` on every shell script they carry. They need
no GPU and no provider account.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "deploy" / "recipes"
IMAGE = "ghcr.io/iturintel/qix:0.1.4-cu12"
PORT = 8000
# docs/user/installation.md: the GPUs qix has code for.
SUPPORTED_GPUS = {"A100", "A100-80GB", "L4", "L40S", "H100", "H200", "B200", "B300"}


def _bash_syntax(script: str) -> None:
    bash = shutil.which("bash")
    assert bash, "bash is needed to check the recipe scripts"
    result = subprocess.run(
        [bash, "-n"], input=script, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_skypilot_task_serves_qix_on_port_8000_with_health_probe():
    task = yaml.safe_load((RECIPES / "skypilot" / "qix.yaml").read_text())

    assert str(task["resources"]["ports"]) == str(PORT)
    gpus = [option["accelerators"] for option in task["resources"]["any_of"]]
    assert gpus, "the task must ask for a GPU"
    for gpu in gpus:
        name, count = gpu.split(":")
        assert name in SUPPORTED_GPUS and count == "1", gpu

    assert task["service"]["readiness_probe"]["path"] == "/health"
    assert {"QIX_MODEL", "QIX_ARGS"} <= set(task["envs"])
    # The token is a secret, so SkyPilot hides it; an empty string, not null, so a launch without one works.
    assert "HF_TOKEN" not in task["envs"] and task["secrets"]["HF_TOKEN"] == ""
    assert task["envs"]["QIX_IMAGE"] == IMAGE
    for block in ("setup", "run"):
        _bash_syntax(task[block])
    assert f"-p {PORT}:{PORT}" in task["run"] and "--gpus all" in task["run"]
    # `sudo docker` drops the caller's environment, so the settings go through a file, not `-e NAME`.
    assert (
        '--env-file "$env_file"' in task["run"] and "-e QIX_MODEL " not in task["run"]
    )
    assert '--user "$(id -u):$(id -g)"' in task["run"]


def test_container_recipes_share_image_port_and_settings():
    template = json.loads((RECIPES / "runpod" / "qix-template.json").read_text())
    assert template["imageName"] == IMAGE
    assert template["ports"] == [f"{PORT}/http"]
    assert template["env"]["QIX_HOST"] == "0.0.0.0" and template["env"][
        "QIX_PORT"
    ] == str(PORT)
    assert template["env"]["QIX_CACHE_DIR"].startswith(template["volumeMountPath"])
    assert template["env"]["HF_HOME"].startswith(template["volumeMountPath"])

    modal_src = (RECIPES / "modal" / "qix_modal.py").read_text()
    tree = ast.parse(modal_src)
    constants = {
        node.targets[0].id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    assert ast.literal_eval(constants["PORT"]) == PORT
    assert f'"QIX_IMAGE", "{IMAGE}"' in modal_src
    assert "@modal.web_server(port=PORT" in modal_src

    for readme in ("vast/README.md", "hf-endpoints/README.md", "runpod/README.md"):
        text = (RECIPES / readme).read_text()
        assert IMAGE in text, readme
        assert re.search(rf"\b{PORT}\b", text), readme

    onstart = (RECIPES / "vast" / "onstart.sh").read_text()
    _bash_syntax(onstart)
    assert 'QIX_PORT="${QIX_PORT:-8000}"' in onstart


def test_vast_onstart_splits_qix_args_like_a_shell_and_reports_a_dead_server(tmp_path):
    """QIX_ARGS splits with shlex rules and never globs; a server that dies at once fails the script."""
    bash = shutil.which("bash")
    assert bash
    version = subprocess.run(
        [bash, "-c", "echo ${BASH_VERSINFO[0]}"],
        capture_output=True,
        text=True,
        check=True,
    )
    if int(version.stdout) < 4:
        pytest.skip("onstart.sh targets the image's bash (5.x)")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    argv_file = tmp_path / "argv"
    server = bindir / "qix-serve"
    server.write_text(
        '#!/bin/sh\nfor a; do printf "%s\\n" "$a"; done > "$ARGV_FILE"\n'
        'echo "QIX_ARGS=${QIX_ARGS-unset}" >> "$ARGV_FILE"\nexit "${STUB_EXIT:-3}"\n'
    )
    server.chmod(0o755)
    (tmp_path / "glob-bait").write_text("")
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "ARGV_FILE": str(argv_file),
        "QIX_MODEL": "org/m",
        "QIX_ARGS": "--served-model-name 'my model' --x '*' ?lob-bait a\\ b",
        "QIX_CACHE_DIR": str(tmp_path / "cache" / "qix"),
        "HF_HOME": str(tmp_path / "cache" / "hf"),
        "QIX_START_CHECK_SECONDS": "1",
    }
    script = RECIPES / "vast" / "onstart.sh"
    result = subprocess.run(
        [bash, str(script)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1, result.stderr
    assert "exited (code 3)" in result.stderr
    lines = argv_file.read_text().splitlines()
    assert lines[:6] == ["--model", "org/m", "--host", "0.0.0.0", "--port", "8000"]
    assert lines[6:12] == [
        "--served-model-name",
        "my model",
        "--x",
        "*",
        "?lob-bait",
        "a b",
    ]
    assert lines[12] == "QIX_ARGS=unset"
    assert (tmp_path / "cache" / "qix.log").exists()

    env["QIX_ARGS"] = "--a 'unterminated"
    result = subprocess.run(
        [bash, str(script)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2, result.stderr


def test_skypilot_direct_path_splits_qix_args_with_shlex(tmp_path):
    """Where qix-serve is on the PATH, the run block passes QIX_ARGS split by shlex rules, with no globbing."""
    bash = shutil.which("bash")
    python3 = shutil.which("python3")
    assert bash and python3
    task = yaml.safe_load((RECIPES / "skypilot" / "qix.yaml").read_text())
    assert "xargs" not in task["run"] and "python3 -I -c" in task["run"]
    bindir = tmp_path / "bin"
    bindir.mkdir()
    argv_file = tmp_path / "argv"
    server = bindir / "qix-serve"
    server.write_text(
        '#!/bin/sh\nfor a; do printf "%s\\n" "$a"; done > "$ARGV_FILE"\n'
        'echo "QIX_ARGS=${QIX_ARGS-unset}" >> "$ARGV_FILE"\n'
    )
    server.chmod(0o755)
    (tmp_path / "glob-bait").write_text("")
    env = {
        "PATH": f"{bindir}:{Path(python3).parent}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "ARGV_FILE": str(argv_file),
        "QIX_MODEL": "org/m",
        "QIX_ARGS": "--served-model-name 'my model' --x '*' ?lob-bait a\\ b",
    }
    result = subprocess.run(
        [bash, "-c", task["run"]],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = argv_file.read_text().splitlines()
    assert lines[:6] == ["--model", "org/m", "--host", "0.0.0.0", "--port", "8000"]
    assert lines[6:12] == [
        "--served-model-name",
        "my model",
        "--x",
        "*",
        "?lob-bait",
        "a b",
    ]
    assert lines[12] == "QIX_ARGS=unset"

    env["QIX_ARGS"] = "--a 'unterminated"
    result = subprocess.run(
        [bash, "-c", task["run"]],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2, result.stderr
