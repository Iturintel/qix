"""Guard against the missing-module-import defect class in `python/tnd`.

Anchored on `python/tnd/model_loader.py`, where commit `8c2f2e8` added
`os.environ` reads (DSA gating in `load_model`, `_classify_deliberate_skip`,
`_load_single_safetensors`, `_load_via_hf`) without a module-level
`import os` — a `NameError` on every GLM-5.2 / DSA-shaped load. `py_compile`
does not catch it and the loader needs torch + weights to exercise, so the
check is static: every name a function reads as a global must be bound at
module scope or be a builtin.

Torch-free by construction (stdlib `symtable` only). Lives under
`tests/ci_core/` because that is the collection root the packaging workflow
names (`.github/workflows/build-package-release.yml:1145`).
"""

from __future__ import annotations

import builtins
import symtable
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = REPO_ROOT / "python" / "tnd"

# Module dunders are bound by the import machinery, not by the source text,
# so symtable reports them as unbound globals.
_MODULE_DUNDERS = {"__file__", "__name__", "__doc__", "__package__", "__spec__"}


def _undefined_globals(path: Path) -> list[tuple[str, str]]:
    source = path.read_text(encoding="utf-8")
    if "import *" in source:
        # A star-import binds names symtable cannot see; skip rather than lie.
        return []
    top = symtable.symtable(source, str(path), "exec")
    module_bound = {
        sym.get_name()
        for sym in top.get_symbols()
        if sym.is_assigned() or sym.is_imported()
    }
    found: set[tuple[str, str]] = set()

    def walk(table: symtable.SymbolTable) -> None:
        for child in table.get_children():
            for sym in child.get_symbols():
                name = sym.get_name()
                if not sym.is_global() or sym.is_assigned():
                    continue
                if name in module_bound or name in _MODULE_DUNDERS:
                    continue
                if hasattr(builtins, name):
                    continue
                found.add((child.get_name(), name))
            walk(child)

    walk(top)
    return sorted(found)


class TestNoUndefinedGlobals(unittest.TestCase):
    def test_model_loader_binds_every_global_it_reads(self) -> None:
        loader = PACKAGE / "model_loader.py"
        self.assertTrue(loader.is_file(), f"missing {loader}")
        self.assertEqual([], _undefined_globals(loader))

    def test_package_binds_every_global_it_reads(self) -> None:
        offenders = {
            str(path.relative_to(REPO_ROOT)): _undefined_globals(path)
            for path in sorted(PACKAGE.rglob("*.py"))
            if _undefined_globals(path)
        }
        self.assertEqual({}, offenders)


if __name__ == "__main__":
    unittest.main()
