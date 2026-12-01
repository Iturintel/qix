#!/usr/bin/env python3
"""Re-derive the in-tree half of the third-party inventory and check it against the JSON.

The inventory (``docs/delivery/third-party-inventory.json``) lists every piece of third-party
code the repository carries or fetches, with its licence. Most of its facts (the licence of an
upstream tag, whether upstream has a NOTICE file) were read from upstream by hand. This script
re-derives the facts that live in this tree, so a new vendored file or a new fetched dependency
cannot land without a row:

1. **Licence and provenance markers.** Every tracked file under the scan roots whose text holds a
   licence header (``SPDX-License-Identifier``, ``Copyright (c)``, the Apache or MIT preamble,
   ``MODULE_LICENSE(``) or a provenance line (``Vendored from``, ``Adapted from``, ``Ported from``,
   ``Transcribed from``, ``Design from SGLang 0.5.23 (``, ``Mirrors FlashInfer csrc/batch_decode.cu``:
   a project name followed by an upstream file path), and every file named ``LICENSE*``,
   ``COPYING*`` or ``NOTICE*``. Each must match a ``paths`` glob of a ``vendored`` entry or the
   ``path`` of a ``not_third_party`` entry.
2. **FetchContent pins.** Every ``FetchContent_Declare`` in a tracked ``CMakeLists.txt`` or
   ``*.cmake`` file: its name, repository (or URL) and pin (``GIT_TAG``, or the URL). A pin written
   as ``${VAR}`` is resolved from ``set(VAR "value" ...)`` when that value is a non-empty literal,
   and kept as written otherwise. Each must equal a ``fetched`` entry's ``cmake_name``,
   ``repository`` and ``cmake_pin``.
3. **System libraries.** Every library a tracked CMake file looks for or links:
   ``find_package(Name)`` -> ``find_package:Name``; each name ``find_library`` searches for ->
   ``find_library:name``; each header ``find_path`` searches for -> ``find_path:header``; each
   ``target_link_libraries`` item that is not a target this tree defines -> ``link:item``
   (``${CMAKE_DL_LIBS}`` reads as ``link:dl``; other ``${VAR}`` items and generator expressions are
   skipped, because the ``find_*`` call that set the variable is already a reference). Each reference
   must match a ``cmake_match`` glob of a ``system_libraries`` entry, or of a ``fetched`` entry for a
   target a fetched dependency defines (``link:absl::*``). A glob that matches no reference is stale.
   Each library a tracked ``python/**.py`` file loads by name with ``ctypes.util.find_library("name")``
   -> ``ctypes:name`` must match a ``load_match`` glob of a ``system_libraries`` entry, the same way
   (TND's own ``tnd*`` libraries are skipped). Each library a tracked ``csrc/**`` file loads with a
   literal ``dlopen("lib<name>.so...")`` -> ``dlopen:name`` is matched the same way (a ``dlopen``
   whose argument is a variable, such as the plugin loader's, is skipped). A ``load_match`` glob that
   matches no load is stale.
4. **Other pins in code.** ``DEEPGEMM_COMMIT`` in ``python/tnd/kernels/deepgemm_ops.py`` must equal
   the ``deepgemm`` entry's ``pin``. Every ``.gitmodules`` submodule must have a ``fetched`` entry
   of kind ``git_submodule`` (there are none today).

The check also fails on stale rows: a ``vendored`` glob or a ``not_third_party`` path that matches
no tracked file, and a ``fetchcontent`` row whose declaration is gone.

Usage::

    python3 scripts/third_party_inventory.py            # check; exit 0 clean, 1 problems, 2 could not run
    python3 scripts/third_party_inventory.py --derive   # print what the tree says, as JSON

Plan
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

INVENTORY = "docs/delivery/third-party-inventory.json"

# Directories whose files are scanned for licence and provenance markers. docs/ is not scanned:
# it quotes licences in prose on purpose. The vendored copies under docs/ are listed by hand.
SCAN_ROOTS = ("csrc/", "include/", "python/", "tests/", "cmake/", "driver/", "preload/", "plugins/")
SCAN_SUFFIXES = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inl", ".py", ".cmake", ".txt", ".md")

MARKER = re.compile(
    r"SPDX-License-Identifier"
    r"|\bCopyright (?:\([cC]\) )?[0-9]{4}"
    r"|\bCopyright \([cC]\)"
    r"|Licensed under the Apache License"
    r"|Permission is hereby granted"
    r"|MODULE_LICENSE\("
    r"|\b(?:[Vv]endored|[Aa]dapted|[Pp]orted|[Tt]ranscribed)(?: VERBATIM| verbatim)? from\b"
    r"|\b(?:Design|Layout) from [A-Z][A-Za-z]+ [0-9.]+ \("
    # A file that follows a named upstream file ("Mirrors FlashInfer csrc/batch_decode.cu",
    # "mirrors vLLM's proven csrc/quantization/..."). An upstream path is required, so a design note
    # such as "mirrors vLLM's FreeKVCacheBlockQueue" is not a marker. #1088 review, 2026-11-28.
    r"|\b[Mm]irror(?:s|ing|ed)? (?:vLLM|SGLang|FlashInfer|TensorRT-LLM|TRT-LLM|CUTLASS|DeepGEMM"
    r"|FlashMLA|PyTorch|XGrammar)(?:'s)?(?: (?:v?[0-9.]+|proven))? `{0,2}[\w.-]*(?:/[\w.-]+)+"
)
LICENCE_FILE = re.compile(r"(^|/)(LICEN[CS]E|COPYING|NOTICE)[^/]*$")

DEEPGEMM_FILE = "python/tnd/kernels/deepgemm_ops.py"
DEEPGEMM_PIN = re.compile(r'^DEEPGEMM_COMMIT\s*=\s*"([0-9a-fA-F]+)"', re.M)


class CouldNotRun(Exception):
    """The tree or the inventory could not be read."""


def tracked_files(root: Path) -> list[str]:
    """Repo-relative paths git tracks; a plain walk when there is no git."""
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], check=True,
                             capture_output=True).stdout.decode()
        return sorted(p for p in out.split("\0") if p)
    except (OSError, subprocess.CalledProcessError):
        files = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            for name in filenames:
                files.append(os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/"))
        return sorted(files)


def glob_regex(pattern: str) -> re.Pattern:
    """``**`` spans directories, ``*`` and ``?`` stay inside one path component."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def marker_files(root: Path, files: list[str]) -> list[str]:
    hits = []
    for rel in files:
        if not rel.startswith(SCAN_ROOTS):
            continue
        if LICENCE_FILE.search(rel):
            hits.append(rel)
            continue
        if not rel.endswith(SCAN_SUFFIXES):
            continue
        try:
            text = (root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if MARKER.search(text):
            hits.append(rel)
    return hits


def _strip_cmake_comments(text: str) -> str:
    # CMake comments start at '#' outside a quoted string. The fetch blocks hold no '#' inside quotes
    # except in URLs, which carry none here; a bracket comment is not used in these files.
    lines = []
    for line in text.splitlines():
        in_quote, cut = False, len(line)
        for i, ch in enumerate(line):
            if ch == '"':
                in_quote = not in_quote
            elif ch == "#" and not in_quote:
                cut = i
                break
        lines.append(line[:cut])
    return "\n".join(lines)


SET_LITERAL = re.compile(r'\bset\(\s*([A-Za-z0-9_]+)\s+"([^"]*)"')


def fetchcontent_pins(root: Path, files: list[str]) -> list[dict]:
    cmake_files = [f for f in files if f.endswith(("CMakeLists.txt", ".cmake"))]
    texts = {}
    for rel in cmake_files:
        try:
            texts[rel] = _strip_cmake_comments((root / rel).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    literals: dict[str, str] = {}
    for text in texts.values():
        for name, value in SET_LITERAL.findall(text):
            if value and name not in literals:
                literals[name] = value

    def resolve(token: str) -> str:
        return re.sub(r"\$\{([A-Za-z0-9_]+)\}", lambda m: literals.get(m.group(1), m.group(0)), token)

    decls = []
    for rel, text in texts.items():
        for m in re.finditer(r"FetchContent_Declare\s*\(", text):
            depth, i = 1, m.end()
            while i < len(text) and depth:
                depth += {"(": 1, ")": -1}.get(text[i], 0)
                i += 1
            tokens = text[m.end():i - 1].split()
            if not tokens:
                continue
            fields = {}
            for key in ("GIT_REPOSITORY", "GIT_TAG", "URL", "URL_HASH"):
                if key in tokens:
                    j = tokens.index(key)
                    if j + 1 < len(tokens):
                        fields[key] = resolve(tokens[j + 1])
            decls.append({
                "cmake_name": tokens[0],
                "repository": fields.get("GIT_REPOSITORY", fields.get("URL", "")),
                "cmake_pin": fields.get("GIT_TAG", fields.get("URL_HASH", "")),
                "declared_in": rel,
            })
    return sorted(decls, key=lambda d: (d["cmake_name"], d["cmake_pin"]))


def _calls(text: str, command: str) -> list[list[str]]:
    """The argument tokens of every ``command(...)`` call in comment-stripped CMake text."""
    out = []
    for m in re.finditer(r"(?<![A-Za-z0-9_])" + command + r"\s*\(", text, re.I):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        out.append(re.findall(r'"[^"]*"|[^\s"]+', text[m.end():i - 1]))
    return out


# Keywords that end the name list of find_library / find_path.
_FIND_KEYWORDS = {"HINTS", "PATHS", "PATH_SUFFIXES", "DOC", "REQUIRED", "NO_DEFAULT_PATH", "NAMES_PER_DIR",
                  "NO_CACHE", "VALIDATOR", "ENV", "NO_CMAKE_PATH", "NO_CMAKE_ENVIRONMENT_PATH",
                  "NO_SYSTEM_ENVIRONMENT_PATH", "NO_CMAKE_SYSTEM_PATH", "CMAKE_FIND_ROOT_PATH_BOTH",
                  "ONLY_CMAKE_FIND_ROOT_PATH", "NO_CMAKE_FIND_ROOT_PATH", "NO_PACKAGE_ROOT_PATH"}
_LINK_KEYWORDS = {"PRIVATE", "PUBLIC", "INTERFACE", "LINK_PRIVATE", "LINK_PUBLIC", "LINK_INTERFACE_LIBRARIES",
                  "debug", "optimized", "general"}


def _find_names(tokens: list[str]) -> list[str]:
    if len(tokens) < 2:
        return []
    if "NAMES" in tokens:
        names = []
        for tok in tokens[tokens.index("NAMES") + 1:]:
            if tok in _FIND_KEYWORDS:
                break
            names.append(tok.strip('"'))
        return names
    return [tokens[1].strip('"')]


def system_library_refs(root: Path, files: list[str]) -> list[str]:
    """Every library reference in the tracked CMake files, as ``kind:name`` strings."""
    texts = []
    for rel in files:
        if rel.endswith(("CMakeLists.txt", ".cmake")):
            try:
                texts.append(_strip_cmake_comments((root / rel).read_text(encoding="utf-8", errors="replace")))
            except OSError:
                continue
    # Targets this tree defines: add_library and friends, plus the first argument of a call to a
    # function or macro the tree defines (csrc/quant/sm90 makes its objects through _tnd_sm90_tu).
    helpers = {t[0].lower() for text in texts for cmd in ("function", "macro") for t in _calls(text, cmd) if t}
    defined: set[str] = set()
    for text in texts:
        for cmd in ("add_library", "add_executable", "pybind11_add_module", "add_custom_target", *helpers):
            defined.update(t[0] for t in _calls(text, cmd) if t)
    refs: set[str] = set()
    for text in texts:
        refs.update(f"find_package:{t[0]}" for t in _calls(text, "find_package") if t)
        for cmd in ("find_library", "find_path"):
            for t in _calls(text, cmd):
                refs.update(f"{cmd}:{name}" for name in _find_names(t))
        for t in _calls(text, "target_link_libraries"):
            for item in t[1:]:
                if item == "${CMAKE_DL_LIBS}":
                    refs.add("link:dl")
                elif item in _LINK_KEYWORDS or item in defined or "$" in item:
                    continue
                else:
                    refs.add("link:" + (item[2:] if item.startswith("-l") else item))
    return sorted(refs)


CTYPES_LOAD = re.compile(r"""find_library\(\s*["']([^"']+)["']\s*\)""")
# dlopen("libnvidia-ml.so.1", ...) -> nvidia-ml. Only a string literal counts; dlopen(path.c_str())
# names no library.
DLOPEN_LOAD = re.compile(r"""\bdlopen\(\s*"lib([A-Za-z0-9_+-]+?)\.so[^"]*"\s*[,)]""")


def runtime_library_refs(root: Path, files: list[str]) -> list[str]:
    """Every library TND loads by name at run time: ``ctypes:name`` for a Python
    ``ctypes.util.find_library("name")``, ``dlopen:name`` for a C++ ``dlopen("libname.so...")``."""
    refs = set()
    for rel in files:
        if rel.startswith("python/") and rel.endswith(".py"):
            pattern, prefix = CTYPES_LOAD, "ctypes"
        elif rel.startswith("csrc/"):
            pattern, prefix = DLOPEN_LOAD, "dlopen"
        else:
            continue
        try:
            text = (root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for name in pattern.findall(text):
            if not name.startswith("tnd"):
                refs.add(f"{prefix}:{name}")
    return sorted(refs)


def gitmodules(root: Path) -> list[dict]:
    path = root / ".gitmodules"
    if not path.exists():
        return []
    mods, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        m = re.match(r'\[submodule "(.+)"\]', line)
        if m:
            cur = {"name": m.group(1)}
            mods.append(cur)
        elif cur is not None and "=" in line:
            key, value = (s.strip() for s in line.split("=", 1))
            cur[key] = value
    return mods


def derive(root: Path) -> dict:
    files = tracked_files(root)
    if not files:
        raise CouldNotRun(f"no files found under {root}")
    deepgemm = None
    dg = root / DEEPGEMM_FILE
    if dg.exists():
        m = DEEPGEMM_PIN.search(dg.read_text(encoding="utf-8"))
        deepgemm = m.group(1) if m else None
    return {
        "marker_files": marker_files(root, files),
        "fetchcontent": fetchcontent_pins(root, files),
        "system_libraries": system_library_refs(root, files),
        "runtime_libraries": runtime_library_refs(root, files),
        "deepgemm_commit": deepgemm,
        "gitmodules": gitmodules(root),
        "_files": files,
    }


def check(root: Path, inventory: dict, derived: dict | None = None) -> list[str]:
    """Every problem as one line; an empty list means the inventory covers the tree."""
    derived = derived or derive(root)
    files = derived["_files"]
    problems: list[str] = []

    vendored = inventory.get("vendored", [])
    own = inventory.get("not_third_party", [])
    fetched = inventory.get("fetched", [])

    globs = [(e["id"], g, glob_regex(g)) for e in vendored for g in e.get("paths", [])]
    own_paths = {e["path"] for e in own}

    for rel in derived["marker_files"]:
        if rel in own_paths or any(rx.match(rel) for _, _, rx in globs):
            continue
        problems.append(f"{rel}: licence or provenance marker, but no `vendored` entry covers it "
                        f"and it is not in `not_third_party`")

    for entry_id, g, rx in globs:
        if not any(rx.match(f) for f in files):
            problems.append(f"vendored `{entry_id}`: glob {g} matches no tracked file")
    for path in sorted(own_paths):
        if path not in files:
            problems.append(f"not_third_party: {path} is not a tracked file")

    fc_rows = {e["cmake_name"]: e for e in fetched if e.get("kind") == "fetchcontent"}
    seen = set()
    for d in derived["fetchcontent"]:
        seen.add(d["cmake_name"])
        row = fc_rows.get(d["cmake_name"])
        if row is None:
            problems.append(f"FetchContent `{d['cmake_name']}` ({d['declared_in']}): no `fetched` entry")
            continue
        for key in ("repository", "cmake_pin"):
            if row.get(key) != d[key]:
                problems.append(f"FetchContent `{d['cmake_name']}`: {key} is {d[key]!r} in CMake, "
                                f"{row.get(key)!r} in the inventory")
    for name in sorted(set(fc_rows) - seen):
        problems.append(f"fetched `{name}`: no FetchContent_Declare of that name any more")

    dg_rows = [e for e in fetched if e.get("id") == "deepgemm"]
    if derived["deepgemm_commit"] is not None:
        if not dg_rows:
            problems.append(f"{DEEPGEMM_FILE}: DEEPGEMM_COMMIT is set, but no `deepgemm` entry")
        elif dg_rows[0].get("pin") != derived["deepgemm_commit"]:
            problems.append(f"deepgemm: DEEPGEMM_COMMIT is {derived['deepgemm_commit']!r}, "
                            f"the inventory says {dg_rows[0].get('pin')!r}")

    matchers = [(e.get("id", e.get("name", "?")), g, glob_regex(g))
                for e in inventory.get("system_libraries", []) + fetched for g in e.get("cmake_match", [])]
    refs = derived.get("system_libraries", [])
    for ref in refs:
        if not any(rx.match(ref) for _, _, rx in matchers):
            problems.append(f"CMake {ref}: no inventory entry (add a `system_libraries` row, or a "
                            f"`cmake_match` on the `fetched` row whose dependency defines it)")
    for entry_id, g, rx in matchers:
        if not any(rx.match(ref) for ref in refs):
            problems.append(f"`{entry_id}`: cmake_match {g} matches nothing CMake finds or links")

    loaders = [(e.get("id", e.get("name", "?")), g, glob_regex(g))
               for e in inventory.get("system_libraries", []) for g in e.get("load_match", [])]
    loads = derived.get("runtime_libraries", [])
    for ref in loads:
        if not any(rx.match(ref) for _, _, rx in loaders):
            problems.append(f"Run-time load {ref}: no `system_libraries` row has a `load_match` for it")
    for entry_id, g, rx in loaders:
        if not any(rx.match(ref) for ref in loads):
            problems.append(f"`{entry_id}`: load_match {g} matches nothing TND loads at run time")

    sub_rows = {e.get("submodule_path") for e in fetched if e.get("kind") == "git_submodule"}
    for mod in derived["gitmodules"]:
        if mod.get("path") not in sub_rows:
            problems.append(f".gitmodules `{mod.get('path')}`: no `fetched` entry of kind git_submodule")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--inventory", default=None, help=f"default: <root>/{INVENTORY}")
    ap.add_argument("--derive", action="store_true", help="print the derived facts and exit")
    args = ap.parse_args(argv)
    root = Path(args.root)
    try:
        derived = derive(root)
        if args.derive:
            shown = {k: v for k, v in derived.items() if not k.startswith("_")}
            print(json.dumps(shown, indent=2))
            return 0
        inv_path = Path(args.inventory) if args.inventory else root / INVENTORY
        inventory = json.loads(inv_path.read_text(encoding="utf-8"))
    except (CouldNotRun, OSError, ValueError) as exc:
        print(f"third_party_inventory: could not run: {exc}", file=sys.stderr)
        return 2
    problems = check(root, inventory, derived)
    for p in problems:
        print(p)
    if problems:
        print(f"third_party_inventory: {len(problems)} problem(s); update {INVENTORY}", file=sys.stderr)
        return 1
    print(f"third_party_inventory: {len(derived['marker_files'])} marked files, "
          f"{len(derived['fetchcontent'])} FetchContent declarations, "
          f"{len(derived['system_libraries'])} CMake library references and "
          f"{len(derived['runtime_libraries'])} run-time loads (ctypes, dlopen) are in the inventory")
    return 0


if __name__ == "__main__":
    sys.exit(main())
