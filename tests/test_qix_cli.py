"""CPU-only tests for the `qix` command (python/tnd/cli.py): short-name resolution and dispatch.

Two contracts are pinned. Resolution: a short name maps to its checkpoint, a Hugging Face id and a
local path pass through, an unknown name fails with suggestions, and every short name is one the
user docs list. Dispatch: `run`, `plan` and `serve` exec the launcher with the right arguments, and
`doctor` runs qix_doctor and says plainly when this build does not have it.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pytest

from tnd import cli

ROOT = Path(__file__).resolve().parents[1]


def test_resolution_short_name_hub_id_path_and_unknown(tmp_path):
    rows = cli.load_aliases()
    assert cli.resolve_model("qwen2.5-7b", rows) == "Qwen/Qwen2.5-7B-Instruct"
    assert cli.resolve_model("GPT-OSS-20B", rows) == "openai/gpt-oss-20b"
    assert cli.resolve_model("org/some-model", rows) == "org/some-model"
    local = tmp_path / "qwen2.5-7b"
    local.mkdir()
    assert cli.resolve_model(str(local), rows) == str(local)
    # A directory in the working directory with a short name's spelling wins over the alias.
    assert cli.resolve_model("qwen2.5-7b", rows, exists=lambda p: True) == "qwen2.5-7b"
    with pytest.raises(cli.ResolveError, match="did you mean: qwen2.5-7b"):
        cli.resolve_model("qwen2.5-7", rows)

    # Every short name names an architecture the model registry lists and is in the user docs' table.
    names = [r["name"] for r in rows]
    assert len(names) == len(set(n.lower() for n in names))
    page = (ROOT / "docs/user/supported-models.md").read_text()
    for r in rows:
        assert f"`{r['architecture']}`" in page, r
        assert re.search(rf"\|\s*`{re.escape(r['name'])}`\s*\|\s*`{re.escape(r['hf_id'])}`\s*\|", page), r


def test_dispatch_run_plan_serve_doctor_models(monkeypatch, tmp_path):
    launcher = tmp_path / "qix-serve"
    launcher.write_text("#!/bin/sh\n")
    launcher.chmod(0o755)
    monkeypatch.setattr(cli, "find_launcher", lambda: str(launcher))
    monkeypatch.delenv("QIX_MODEL", raising=False)
    calls = []

    def fake_exec(prog, argv):
        calls.append(argv[1:])

    assert cli.main(["run", "qwen3-30b-a3b", "--port", "9000"], execv=fake_exec) == 0
    assert cli.main(["plan", "deepseek-v4-flash"], execv=fake_exec) == 0
    assert cli.main(["serve", "--model", "x/y", "--host", "0.0.0.0"], execv=fake_exec) == 0
    monkeypatch.setenv("QIX_MODEL", "llama3.1-8b")
    assert cli.main(["run"], execv=fake_exec) == 0
    assert cli.main(["plan"], execv=fake_exec) == 0
    assert calls == [
        ["--model", "Qwen/Qwen3-30B-A3B", "--port", "9000"],
        ["--dry-run", "--model", "deepseek-ai/DeepSeek-V4-Flash"],
        ["--model", "x/y", "--host", "0.0.0.0"],
        ["--model", "meta-llama/Llama-3.1-8B-Instruct"],
        ["--dry-run", "--model", "meta-llama/Llama-3.1-8B-Instruct"],
    ]

    err = io.StringIO()
    assert cli.main(["run", "no-such-model"], execv=fake_exec, err=err) == cli.EXIT_USAGE
    assert cli.main(["run", "qwen2.5-7b", "--model", "a/b"], execv=fake_exec, err=err) == cli.EXIT_USAGE
    assert len(calls) == 5

    # doctor: qix_doctor when present, else a plain message. `tnd.doctor` is never imported.
    import importlib
    import types
    real_import = importlib.import_module
    present = {}

    def fake_import(name, *a, **k):
        if name in ("qix_doctor", "tnd.doctor"):
            if name == "tnd.doctor":
                raise AssertionError("qix doctor must not import tnd.doctor")
            if name not in present:
                raise ModuleNotFoundError(f"No module named '{name}'", name=name)
            return present[name]
        return real_import(name, *a, **k)

    monkeypatch.setattr(cli.importlib, "import_module", fake_import)
    err = io.StringIO()
    assert cli.main(["doctor"], err=err) == cli.EXIT_NOT_FOUND
    assert "qix-doctor is not in this build" in err.getvalue()
    assert cli.DOCTOR_MODULES == ("qix_doctor",)
    seen = []
    present["qix_doctor"] = types.SimpleNamespace(main=lambda a: seen.append(("qix", a)) or 1)
    assert cli.main(["doctor", "--json"]) == 1
    present["qix_doctor"] = types.SimpleNamespace(main=lambda a: seen.append(("qix", a)))
    assert cli.main(["doctor"]) == 0
    assert seen == [("qix", ["--json"]), ("qix", [])]
    # A dependency missing inside a present doctor is an error, not "absent".
    def broken(name, *a, **k):
        if name == "qix_doctor":
            raise ModuleNotFoundError("No module named 'psutil'", name="psutil")
        return fake_import(name, *a, **k)
    monkeypatch.setattr(cli.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="psutil"):
        cli.main(["doctor"])

    out = io.StringIO()
    assert cli.main(["models"], out=out) == 0
    assert "qwen2.5-7b" in out.getvalue() and "Qwen/Qwen2.5-7B-Instruct" in out.getvalue()

    # Installation: pip writes <venv>/bin/qix from pyproject's [project.scripts], the wheel carries the
    # short-name table, and `cmake --install` writes a launcher from scripts/qix.in.
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert re.search(r'^\[project\.scripts\]\nqix = "tnd\.cli:main"$', pyproject, re.MULTILINE)
    assert '"model_aliases.json"' in (ROOT / "setup.py").read_text()
    assert "scripts/qix.in" in (ROOT / "CMakeLists.txt").read_text()
