"""Keep ``sys.modules`` honest across stub-driven test files.

Three test files (`test_sglang_tnd_moe`, `_ep`, `_deepep`) import the module
under test against stubbed `torch`/`tnd`/`sglang` entries, and restore a
pristine snapshot in ``tearDownModule``. The snapshot has a trap that cost a
day twice:

**A snapshot taken at module import is stale by teardown.** pytest imports
every collected file BEFORE any test runs, so a later file's module-scope
``import torch`` (e.g. `test_moe_align_sentinel.py:75`) lands AFTER an earlier
file's snapshot recorded ``torch -> None``. The earlier file's teardown then
faithfully restores its stale snapshot -- popping REAL torch -- and the next
``import torch`` re-executes ``torch/__init__.py`` in a process whose C state
survived: ``RuntimeError: Only a single TORCH_LIBRARY can be used to register
the namespace triton``. 24 failures, present only in one collection order,
which is what made it look like a test bug instead of process corruption.

Two functions close it:

* every stub carries ``_tnd_test_stub = True`` so it can never be mistaken for
  a real module;
* ``refresh_pristine`` runs at the top of each ``_load()`` and re-captures any
  entry that is currently a REAL module, so the snapshot always names the
  newest real state and teardown restores objects, never pops a C extension.
"""

from __future__ import annotations

import sys
import types


def stub_module(name: str) -> types.ModuleType:
    """A ``ModuleType`` marked as ours, so hygiene code can tell it apart."""
    m = types.ModuleType(name)
    m._tnd_test_stub = True
    return m


def refresh_pristine(pristine: dict, names) -> None:
    """Re-capture every entry that is currently a REAL module.

    Call at the top of ``_load()``, before stubbing. A real module seen here
    (imported by another file's collection since our snapshot) becomes the
    thing teardown restores. Our own stubs are skipped by the marker, so a
    second ``_load()`` in the same file cannot poison the snapshot with the
    first call's stub.
    """
    for name in names:
        cur = sys.modules.get(name)
        if cur is not None and not getattr(cur, "_tnd_test_stub", False):
            pristine[name] = cur
