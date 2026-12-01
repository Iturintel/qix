"""Defaults for every pytest run of this directory.

The startup cache (`tnd.startup_cache`) is off unless a test turns
it on (``tests/test_startup_cache.py`` does, in a temp directory). Tests stub the measurements the
cache keeps: with it on, the entry one test writes would install its stubbed table in the next test
with the same key, and land in the user's cache directory. A value set outside (CI, a shell) wins.
"""
import os

os.environ.setdefault("TND_STARTUP_CACHE", "0")
