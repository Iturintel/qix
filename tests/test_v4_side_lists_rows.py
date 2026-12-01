"""The V4 chunk road builds its lists on the side stream only for steps of at most
`SIDE_LISTS_MAX_ROWS` rows (CPU).

The caching allocator keeps one pool per stream. A large prompt step with its lists on
the side stream holds two pools; when memory runs short in the middle of the step, a
flush frees both, and each stream rebuilds its pool from memory the other took: one
flush per layer. 1x B200, V4-Flash: 41-43 flushes a 16,384-row step at 100k-210k
context (+114 ms a step), 2,910 flushes over the quick set plus `j8`; 13 with the lists
on the calling stream above 4,096 rows.

Run: ``python -m pytest tests/test_v4_side_lists_rows.py -q``
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "python"))

from tnd.models import deepseek_v4_attention as A  # noqa: E402


class SideListsRows(unittest.TestCase):

    def test_a_large_step_keeps_its_lists_on_the_calling_stream(self):
        """The case the change makes true: a 16,384-row chunk (and an 8,192-row one, the
        budget's floor rung) builds its lists on the calling stream; a 2,048-row one forks."""
        self.assertFalse(A.side_lists_on(16384))
        self.assertFalse(A.side_lists_on(8192))
        self.assertTrue(A.side_lists_on(2048))

    def test_the_boundary_is_inclusive(self):
        """Boundary: exactly `SIDE_LISTS_MAX_ROWS` rows fork, one more does not."""
        self.assertTrue(A.side_lists_on(A.SIDE_LISTS_MAX_ROWS))
        self.assertFalse(A.side_lists_on(A.SIDE_LISTS_MAX_ROWS + 1))

    def test_the_override(self):
        """``TND_V4_SIDE_LISTS_MAX_ROWS``: unset keeps the default, 0 forks every step (the
        old behaviour), a number sets the bound."""
        self.assertEqual(A.side_lists_max_rows({}), A.SIDE_LISTS_MAX_ROWS)
        self.assertGreater(A.side_lists_max_rows({"TND_V4_SIDE_LISTS_MAX_ROWS": "0"}), 1 << 30)
        self.assertEqual(A.side_lists_max_rows({"TND_V4_SIDE_LISTS_MAX_ROWS": "8192"}), 8192)


if __name__ == "__main__":
    unittest.main()
