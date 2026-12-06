#!/usr/bin/env python3
"""Which FlashInfer release build-bundle.sh may put in the bundle.

    jit-cache-version.py newest INDEX_PAGE_URL   # the newest final flashinfer-jit-cache on the page, below 0.7
    jit-cache-version.py allowed VERSION         # exit 0 when VERSION is below 0.7, 1 otherwise

FlashInfer 0.7 has not been measured on a GPU, so no bundle carries it until one has
. `newest` prints nothing when the page lists no
release below 0.7. Standard library only: build-bundle.sh runs it with the bundle's own Python.
"""
from __future__ import annotations

import re
import sys
import urllib.request

# The first FlashInfer release a bundle may not carry: (major, minor).
CEILING = (0, 7)


def release(version: str) -> tuple[int, ...]:
    """`0.6.17` -> (0, 6, 17); `0.6.18.post1` -> (0, 6, 18, 1); a local suffix (`+cu128`) is ignored."""
    return tuple(int(x) for x in re.findall(r"\d+", version.split("+")[0]))


def allowed(version: str) -> bool:
    return release(version)[:2] < CEILING


def newest(page: str) -> str:
    """The newest final release below CEILING among the page's flashinfer_jit_cache wheels, or ''."""
    found = set(re.findall(r"flashinfer_jit_cache-(\d+(?:\.\d+)*(?:\.post\d+)?)\+cu\d+-", page))
    ok = [v for v in found if allowed(v)]
    return max(ok, key=release) if ok else ""


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "newest":
        print(newest(urllib.request.urlopen(argv[1], timeout=60).read().decode()))
        return 0
    if len(argv) == 2 and argv[0] == "allowed":
        return 0 if allowed(argv[1]) else 1
    print("\n".join(__doc__.strip().splitlines()[2:4]), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
