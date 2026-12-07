"""The qix entry proposed for Hugging Face model pages lists exactly the architectures qix serves.

deploy/huggingface/local-app-qix.ts decides when the "Use this model -> qix" button shows. Its QIX_ARCHITECTURES list
must equal the "Generation models" table of docs/user/supported-models.md: an architecture missing from the list hides
the button on a model qix runs, and an extra one shows it on a model qix refuses. The Node tests beside the entry
check the predicate and the snippet; they run here when Node 22.18 or newer is installed.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "deploy" / "huggingface" / "local-app-qix.ts"
NODE_TEST = ROOT / "deploy" / "huggingface" / "local-app-qix.test.ts"
SUPPORTED = ROOT / "docs" / "user" / "supported-models.md"


def entry_architectures(text: str) -> list[str]:
    block = re.search(r"QIX_ARCHITECTURES[^=]*=\s*\[(.*?)\]", text, re.S)
    assert block, "QIX_ARCHITECTURES not found in local-app-qix.ts"
    return re.findall(r'"([A-Za-z0-9]+)"', block.group(1))


def documented_architectures(text: str) -> list[str]:
    section = text.split("## Generation models", 1)[1].split("\n## ", 1)[0]
    archs: list[str] = []
    for line in section.splitlines():
        if not line.startswith("| `") or line.startswith("| `architectures`"):
            continue
        first_cell = line.split("|")[1]
        archs += re.findall(r"`([A-Za-z0-9]+)`", first_cell)
    return archs


def node_supports_type_stripping(node: str) -> bool:
    out = subprocess.run([node, "--version"], capture_output=True, text=True, check=True).stdout
    major, minor = (int(x) for x in out.strip().lstrip("v").split(".")[:2])
    return (major, minor) >= (22, 18)


class HfLocalAppQixTest(unittest.TestCase):
    def test_architectures_match_supported_models_page(self) -> None:
        entry = entry_architectures(ENTRY.read_text())
        docs = documented_architectures(SUPPORTED.read_text())
        self.assertEqual(len(entry), len(set(entry)), "duplicate architecture in QIX_ARCHITECTURES")
        self.assertTrue(docs, "no architectures parsed from supported-models.md")
        self.assertEqual(sorted(entry), sorted(docs))

    def test_node_tests_pass(self) -> None:
        node = shutil.which("node")
        if node is None or not node_supports_type_stripping(node):
            self.skipTest("Node 22.18 or newer is not installed")
        run = subprocess.run([node, "--test", str(NODE_TEST)], capture_output=True, text=True, cwd=ROOT, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


if __name__ == "__main__":
    unittest.main()
