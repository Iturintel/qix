"""The opt-in layout check of include/tnd/plugin/layout_check.h, compiled with the
system C and C++ compilers the way an outside plugin author would.

(a) TND_PLUGIN_LAYOUT_CHECK() compiles.  (b) A wrong size fails the build.
(c) The header lists exactly the structs the test pins, with the same numbers.
Each under -std=c99 (the negative-array typedef), -std=c11 (_Static_assert) and
C++17 (static_assert). CPU only. A missing compiler fails the test; nothing skips.
"""
import os
import re
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCLUDE = os.path.join(REPO, "include")

GOOD = '#include "tnd/plugin/layout_check.h"\nTND_PLUGIN_LAYOUT_CHECK();\n'
BAD = ('#include "tnd/plugin/layout_check.h"\n'
       "TND_PLUGIN_LAYOUT_ASSERT(wrong, sizeof(tnd_request_ctx) == 95);\n")

MODES = [
    ("cc", "c", ["-std=c99"]),
    ("cc", "c", ["-std=c11"]),
    ("c++", "cpp", ["-std=c++17"]),
]


def _compile(tmp_path, compiler, ext, std, source):
    exe = shutil.which(compiler)
    assert exe is not None, f"{compiler} is not on PATH; this test needs it"
    path = tmp_path / f"probe.{ext}"
    path.write_text(source)
    cmd = [exe, *std, "-pedantic", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
           "-I", INCLUDE, str(path)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("compiler,ext,std", MODES, ids=lambda v: str(v))
def test_layout_check_compiles(tmp_path, compiler, ext, std):
    r = _compile(tmp_path, compiler, ext, std, GOOD)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("compiler,ext,std", MODES, ids=lambda v: str(v))
def test_wrong_size_fails_the_build(tmp_path, compiler, ext, std):
    r = _compile(tmp_path, compiler, ext, std, BAD)
    assert r.returncode != 0, "a wrong size compiled"
    assert "wrong" in r.stderr, r.stderr


def test_no_other_header_includes_it():
    plugin_dir = os.path.join(INCLUDE, "tnd", "plugin")
    for name in os.listdir(plugin_dir):
        if name == "layout_check.h":
            continue
        with open(os.path.join(plugin_dir, name)) as f:
            assert "layout_check.h" not in f.read(), f"{name} includes layout_check.h"


def test_header_lists_every_pinned_struct():
    """A struct added to PIN_SIZE or STARTS_WITH_SIZE in the test must also be
    added to layout_check.h; a struct missing from the header breaks no build."""
    with open(os.path.join(REPO, "tests", "test_plugin_abi.cpp")) as f:
        src = f.read()
    with open(os.path.join(INCLUDE, "tnd", "plugin", "layout_check.h")) as f:
        hdr = f.read()
    pins = {t: int(n) for t, n in re.findall(r"^PIN_SIZE\((\w+), (\d+)\);", src, re.M)}
    starts = set(re.findall(r"^STARTS_WITH_SIZE\((\w+)\);", src, re.M))
    sizes = {t: int(n) for t, n in re.findall(r"sizeof\((\w+)\) == (\d+)u", hdr)}
    offsets = set(re.findall(r"offsetof\((\w+), struct_size\) == 0u", hdr))
    assert pins, "no PIN_SIZE line parsed from tests/test_plugin_abi.cpp"
    assert starts, "no STARTS_WITH_SIZE line parsed from tests/test_plugin_abi.cpp"
    assert sizes == pins
    assert offsets == starts & set(pins)
