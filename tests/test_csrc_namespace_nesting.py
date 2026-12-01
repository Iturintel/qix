"""No C++ source under csrc/ opens `namespace tnd` inside `namespace tnd`.

Why this test exists: on 2026-11-15, PR #944 put a `namespace tnd { ... }`
declaration block at csrc/torch_bindings.cpp:1758, inside the file's outer
`namespace tnd`. That made a second namespace, `tnd::tnd`. Every later
`tnd::X` in the file then looked in the inner namespace and failed:
"'FiDtype' is not a member of 'tnd::tnd'". Build & Package went
red on six jobs (both FP8 probes, both cu130 variants, the vLLM and TRT-LLM
DEBs). A CPU scan of the source finds the same defect in under a second.

Terms used below:
  * scanner -- `nested_tnd_opens`, a brace-depth walk over one file with
    comments and string literals removed. It keeps a stack of the open
    namespaces and reports each `namespace tnd` opened while `tnd` is already
    on the stack.

The three cases:
  1. The change made true: no file under csrc/ has a nested `tnd` today.
  2. The bug's exact shape is caught, including the C++17 `namespace tnd::x`
     spelling.
  3. Boundary: a closed-then-reopened `tnd`, an anonymous namespace inside
     `tnd`, and braces inside comments and strings are not reported.

CPU only, no skip (tests/CORE_TESTS.txt treats a skip as a failure).
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CSRC = REPO / "csrc"
SUFFIXES = {".cpp", ".cc", ".cu", ".cuh", ".h", ".hpp"}

# One pass over the text. Each alternative is a token the scanner cares about;
# comments and literals match first so their braces are never counted.
_TOKEN = re.compile(
    r"""
      (?P<line_comment>//[^\n]*)
    | (?P<block_comment>/\*.*?\*/)
    | (?P<raw_string>R"(?P<delim>[^(\s]{0,16})\(.*?\)(?P=delim)")
    | (?P<string>"(?:\\.|[^"\\\n])*")
    | (?P<char>'(?:\\.|[^'\\\n])+')
    | (?P<namespace>\bnamespace\s+(?P<ns_name>[A-Za-z_][\w:]*)?\s*\{)
    | (?P<open>\{)
    | (?P<close>\})
    """,
    re.DOTALL | re.VERBOSE,
)


def nested_tnd_opens(text: str) -> list[int]:
    """Return the 1-based line of each `namespace tnd` opened inside `tnd`."""
    stack: list[list[str]] = []  # one entry per open brace: namespace names, or []
    hits: list[int] = []
    for m in _TOKEN.finditer(text):
        kind = m.lastgroup
        if kind in ("line_comment", "block_comment", "raw_string", "string", "char"):
            continue
        if kind == "close":
            if stack:
                stack.pop()
            continue
        if kind == "open":
            stack.append([])
            continue
        # kind == "namespace": the outer group closes last, so lastgroup names it.
        name = m.group("ns_name") or ""
        parts = [p for p in name.split("::") if p]
        open_names = {n for entry in stack for n in entry}
        if "tnd" in parts and ("tnd" in open_names or parts.count("tnd") > 1):
            hits.append(text.count("\n", 0, m.start()) + 1)
        stack.append(parts)
    return hits


def _sources() -> list[Path]:
    return sorted(p for p in CSRC.rglob("*") if p.suffix in SUFFIXES and p.is_file())


class NamespaceNesting(unittest.TestCase):
    def test_csrc_has_no_nested_tnd(self) -> None:
        files = _sources()
        self.assertGreater(len(files), 50, f"csrc/ scan found only {len(files)} files")
        bad = []
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            for line in nested_tnd_opens(text):
                bad.append(f"{path.relative_to(REPO)}:{line}")
        self.assertEqual(bad, [], "namespace tnd opened inside namespace tnd: " + ", ".join(bad))

    def test_bug_shape_is_reported(self) -> None:
        src = (
            "namespace tnd {\n"
            "namespace {\n"
            "int helper() { return 1; }\n"
            "} // namespace\n"
            "namespace tnd {\n"  # line 5: the shape from torch_bindings.cpp:1758
            "void launch();\n"
            "} // namespace tnd\n"
            "namespace tnd::detail {\n"  # line 8: C++17 spelling, same defect
            "}\n"
            "}\n"
        )
        self.assertEqual(nested_tnd_opens(src), [5, 8])

    def test_reopen_anonymous_and_literals_are_not_reported(self) -> None:
        src = (
            "// namespace tnd { in a comment\n"
            "/* namespace tnd { } } { */\n"
            "namespace tnd {\n"
            "namespace {\n"
            'const char* s = "namespace tnd { {";\n'
            "char c = '{';\n"
            'const char* r = R"x(namespace tnd { )x";\n'
            "struct S { int f() { return 0; } };\n"
            "}\n"
            "} // namespace tnd\n"
            "namespace tnd {\n"  # reopened after the first one closed: legal
            "void g();\n"
            "}\n"
            "namespace other { namespace tnd_util { } }\n"
        )
        self.assertEqual(nested_tnd_opens(src), [])


if __name__ == "__main__":
    unittest.main()
