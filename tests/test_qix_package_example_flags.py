"""Every `qix-serve` flag the deploy files and the user docs show as an example of an extra flag exists.

On 2026-12-05 an H100 run of `qix-serve --max-model-len 4096` stopped with
`tnd-serve: error: unrecognized arguments: --max-model-len 4096`: qix-serve has no such flag, and the
Helm chart, the plain manifest and the user docs all used it as the example. This test reads the
examples from `deploy/**` and `docs/user/**` and asks qix-serve's own parser
(`tnd.serve.build_arg_parser`, standard library only, no GPU) whether it knows each flag.

What counts as an example (kept narrow so docker, helm and kubectl flags are not checked):
- a `QIX_ARGS` value: `QIX_ARGS=...`, `QIX_ARGS: "..."`, `"QIX_ARGS": "..."`, `env.QIX_ARGS=...`;
- a Helm `args` list: `args: [...]` and `args={...}` (from `--set 'args={...}'`).
Files with `test` in the name hold test data, not examples, and are skipped.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from tnd.serve import build_arg_parser  # noqa: E402

SCAN_DIRS = (ROOT / "deploy", ROOT / "docs" / "user")
SUFFIXES = {".md", ".yaml", ".yml", ".env", ".sh", ".txt", ".hcl", ".tpl", ".conf", ".service", ""}

QIX_ARGS_VALUE = re.compile(r"""QIX_ARGS["']?\s*[:=]\s*(?P<v>[^`\n]*)""")
HELM_ARGS_LIST = re.compile(r"""\bargs\s*(?::\s*\[(?P<a>[^\]\n]*)\]|=\s*\{(?P<b>[^}\n]*)\})""")
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")


def _files() -> list[Path]:
    out = []
    for d in SCAN_DIRS:
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix in SUFFIXES and "test" not in p.name:
                out.append(p)
    return out


def example_flags(text: str) -> list[str]:
    """The `--flags` in the QIX_ARGS values and Helm `args` lists of one file's text."""
    found = []
    for m in QIX_ARGS_VALUE.finditer(text):
        found += FLAG.findall(m.group("v"))
    for m in HELM_ARGS_LIST.finditer(text):
        found += FLAG.findall(m.group("a") or m.group("b") or "")
    return found


def _examples() -> list[tuple[str, str]]:
    return [(str(p.relative_to(ROOT)), f) for p in _files() for f in example_flags(p.read_text(errors="replace"))]


def test_the_scan_finds_the_known_examples():
    # Guards the regexes: if they stop matching, the main test passes on nothing.
    rels = {rel for rel, _ in _examples()}
    assert "deploy/helm/qix/values.yaml" in rels
    assert "deploy/k8s/qix.yaml" in rels
    assert "docs/user/kubernetes.md" in rels


def test_the_scan_catches_the_flag_qix_serve_does_not_have():
    assert example_flags('# QIX_ARGS: "--max-model-len 8192".') == ["--max-model-len"]
    assert example_flags("  --set 'args={--max-model-len,8192}'") == ["--max-model-len"]
    assert example_flags('#   args: ["--max-model-len", "8192"]') == ["--max-model-len"]
    assert example_flags("QIX_ARGS='--plugin-config \"/etc/qix/a b.json\"'") == ["--plugin-config"]
    # Not examples of qix-serve flags: helm's and docker's own flags.
    assert example_flags("helm install qix deploy/helm/qix --set model=x --wait") == []
    assert example_flags("docker run --gpus all -e QIX_MODEL=x qix") == []


@pytest.mark.parametrize("where,flag", _examples())
def test_every_example_flag_is_a_qix_serve_flag(where, flag):
    known = build_arg_parser()._option_string_actions  # exact names; no prefix abbreviation
    assert flag in known, f"{where} shows `{flag}` as a qix-serve flag; qix-serve does not accept it"
