#!/usr/bin/env python3
"""Every test file's `__main__` guard must be the LAST thing in the file.

WHY THIS EXISTS
---------------
`unittest.main()` runs at the point the guard executes. Any TestCase defined
BELOW it does not exist yet, so direct execution silently runs a subset:

    python3 tests/test_serve_forward_cb_error_handling.py   -> Ran 4 tests
    pytest tests/test_serve_forward_cb_error_handling.py    -> 10 passed

pytest is unaffected -- it imports the module, the guard never fires, and every
class is collected. So the two runners disagree about how many tests exist, and
the mode that reports FEWER reports success. Nothing fails; tests simply
vanish.

Found 2026-08-10 after appending a class to a file with `cat >>`, which is the
natural way to produce this and gives no warning. Four other files already had
it, hiding 35 tests between them:

    tests/test_bench_metrics.py             29 -> 36
    tests/test_delivery_runpod.py           85 -> 106
    tests/test_serve_max_num_seqs_auto.py   10 -> 17   (three guards, mid-file)
    tests/test_serve_forward_cb_error_handling.py  4 -> 10

This repository's whole benchmark-gate discipline rests on tests that refuse
things. A test that does not run in one of the two supported runners is the
same failure as a gate nobody reads, which is what INV-040 and
T-LeaderboardQuotesTheChunkCounter were about.
"""

import ast
import glob
import os
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _is_main_guard(node) -> bool:
    if not isinstance(node, ast.If):
        return False
    dumped = ast.dump(node.test)
    return "__name__" in dumped and "__main__" in dumped


class MainGuardPlacementTest(unittest.TestCase):
    def test_no_test_file_defines_anything_after_its_main_guard(self):
        offenders = []

        for path in sorted(glob.glob(os.path.join(REPO, "tests", "**", "*.py"),
                                     recursive=True)):
            try:
                with open(path, encoding="utf-8") as fh:
                    tree = ast.parse(fh.read())
            except (SyntaxError, UnicodeDecodeError):
                # Not our concern here; a broken file fails its own collection.
                continue

            guard_line = None
            for node in tree.body:
                if _is_main_guard(node):
                    guard_line = node.lineno
                    continue
                if guard_line is None:
                    continue
                # A definition after the guard is unreachable under direct
                # execution. Imports and constants after it are harmless.
                if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                                     ast.AsyncFunctionDef)):
                    offenders.append(
                        f"{os.path.relpath(path, REPO)}: `{node.name}` defined "
                        f"at L{node.lineno}, after the __main__ guard at "
                        f"L{guard_line}"
                    )

        self.assertEqual(
            offenders, [],
            "These definitions are invisible to `python3 <file>` because "
            "unittest.main() has already run by the time they are reached. "
            "Move the `if __name__ == \"__main__\":` block to the end of the "
            "file:\n  " + "\n  ".join(offenders),
        )


if __name__ == "__main__":
    unittest.main()
