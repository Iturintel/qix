"""Every build of cpp-httplib in TND waits on sockets with poll(), not select().

Why this test exists: cpp-httplib v0.18.3 uses select() unless
CPPHTTPLIB_USE_POLL is defined, and select() cannot take a descriptor numbered
1,024 or above. The header then refuses that socket: a client connect fails in
0 ms with "Could not establish connection", a server closes the connection
without an answer. tnd-node-router holds two sockets per stream, so at c512 on
4x B300 (2026-11-22 and 2026-11-23) its sockets passed 1,024 and 6-13 of 512
streams got 502 "no copy accepted the request".

The fix is one CMake INTERFACE target, `tnd_httplib`, that carries httplib's
include directory with CPPHTTPLIB_USE_POLL, and one header,
csrc/server/tnd_httplib.h, that refuses to compile without it. A target added
later that takes `${httplib_SOURCE_DIR}` itself, or a file that includes
<httplib.h> directly, brings the 1,024 ceiling back. The same mismatch between
two files of one binary also leaves the linker to keep either build of
httplib's inline functions: before the fix the test binary listened with a
backlog of 5 although tnd_node_router was built with 4,096.

The same v0.18.3 sets SO_REUSEPORT on every listening socket by default. On
2x RTX 5070 Ti (2026-12-18) a stale tnd-node-router and a new
tnd-serve both listened on 127.0.0.1:8000, the kernel split the connections,
and about half the requests got 502. tnd_httplib.h now holds the one bind,
tnd::http::bind_server, which sets SO_REUSEADDR only.

The four cases:
  1. The change made true: `tnd_httplib` defines CPPHTTPLIB_USE_POLL, and
     tnd_httplib.h is an #error without it.
  2. Every tracked C/C++/CUDA source that includes httplib.h is tnd_httplib.h.
  3. Every CMake command that names `httplib_SOURCE_DIR` or a CPPHTTPLIB_*
     definition belongs to `tnd_httplib`, and no Python package build file
     compiles httplib.
  4. No engine source outside tnd_httplib.h binds an httplib server itself
     (bind_to_port, bind_to_any_port, listen(host, port)) or sets its socket
     options, and bind_server sets SO_REUSEADDR and never SO_REUSEPORT. Test
     sources under tests/ are left out: their stand-in servers never ship.

CPU only, no skip (tests/CORE_TESTS.txt treats a skip as a failure).
"""

from __future__ import annotations

import os
import re
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WRAPPER = "csrc/server/tnd_httplib.h"
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".cu", ".cuh"}
PY_BUILD_NAMES = {"setup.py", "pyproject.toml", "setup.cfg"}
_SKIP_DIRS = {".git", "_deps", "node_modules", "old_docs", "results", ".claude"}

_INCLUDE_HTTPLIB = re.compile(r'^\s*#\s*include\s*[<"](?:[\w./-]*/)?httplib\.h[>"]', re.M)
# An httplib server bound or given socket options outside bind_server:
# srv.bind_to_port(...), p->bind_to_any_port(...), srv.set_socket_options(...),
# or srv.listen(host, port). HttpServer::listen() takes no argument and a
# ::listen(fd, n) system call has no `.` or `->`, so neither matches.
_SERVER_BIND = re.compile(
    r"(?:\.|->)\s*(?:bind_to_port|bind_to_any_port|set_socket_options)\s*\("
    r"|(?:\.|->)\s*listen\s*\(\s*[^)\s]")
# A CMake command with its arguments. Arguments hold no parentheses here
# (`${...}` and `$<...>` have none), so one level is enough.
_CMAKE_COMMAND = re.compile(r"\b([A-Za-z_]\w*)\s*\(([^()]*)\)", re.S)


def tracked_files() -> list[str]:
    """Repo-relative paths git tracks or would track (new files not yet added
    included); a directory walk when git is absent."""
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others",
                              "--exclude-standard"], cwd=REPO, capture_output=True,
                             check=True, timeout=60).stdout
        files = [p for p in out.decode().split("\0") if p]
        if files:
            return files
    except (OSError, subprocess.SubprocessError):
        pass
    found = []
    for root, dirs, names in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith("build")]
        for n in names:
            found.append(os.path.relpath(os.path.join(root, n), REPO))
    return found


def strip_cmake_comments(text: str) -> str:
    """CMake text with `#` line comments removed; a `#` inside a quoted
    argument is kept."""
    out = []
    for line in text.splitlines():
        in_quote = False
        cut = len(line)
        for i, ch in enumerate(line):
            if ch == '"' and (i == 0 or line[i - 1] != "\\"):
                in_quote = not in_quote
            elif ch == "#" and not in_quote:
                cut = i
                break
        out.append(line[:cut])
    return "\n".join(out)


def cmake_commands(text: str) -> list[tuple[str, list[str]]]:
    """(command name lowercased, argument words) for each command in `text`."""
    return [(m.group(1).lower(), m.group(2).split())
            for m in _CMAKE_COMMAND.finditer(strip_cmake_comments(text))]


def httplib_violations(name: str, args: list[str]) -> list[str]:
    """What is wrong with one CMake command, or [] when it is fine."""
    bad = []
    joined = " ".join(args)
    if "httplib_SOURCE_DIR" in joined and not (
            name == "target_include_directories" and args[:1] == ["tnd_httplib"]):
        bad.append(f"{name}({joined}) takes httplib's directory outside tnd_httplib")
    if "CPPHTTPLIB_" in joined and not (
            name == "target_compile_definitions" and args[:1] == ["tnd_httplib"]):
        bad.append(f"{name}({joined}) sets a CPPHTTPLIB_ definition outside tnd_httplib")
    return bad


class HttplibPollGuard(unittest.TestCase):
    def test_tnd_httplib_defines_poll_and_the_wrapper_refuses_select(self):
        cmake = (REPO / "CMakeLists.txt").read_text()
        defs = [args for name, args in cmake_commands(cmake)
                if name == "target_compile_definitions" and args[:1] == ["tnd_httplib"]]
        self.assertEqual(len(defs), 1, "one target_compile_definitions(tnd_httplib ...)")
        self.assertIn("CPPHTTPLIB_USE_POLL", defs[0])
        self.assertIn("CPPHTTPLIB_LISTEN_BACKLOG=4096", defs[0])
        incs = [args for name, args in cmake_commands(cmake)
                if name == "target_include_directories" and args[:1] == ["tnd_httplib"]]
        self.assertEqual(incs, [["tnd_httplib", "INTERFACE", "${httplib_SOURCE_DIR}"]])

        wrapper = (REPO / WRAPPER).read_text()
        guard = re.search(r"#ifndef\s+CPPHTTPLIB_USE_POLL\s*\n\s*#error\b", wrapper)
        self.assertIsNotNone(guard, f"{WRAPPER} must #error without CPPHTTPLIB_USE_POLL")
        self.assertLess(guard.start(), wrapper.index("#include <httplib.h>"),
                        "the #error must come before the include")

    def test_only_the_wrapper_includes_httplib(self):
        includers = []
        for rel in tracked_files():
            if Path(rel).suffix not in SOURCE_SUFFIXES:
                continue
            try:
                text = (REPO / rel).read_text(errors="replace")
            except OSError:
                continue
            if _INCLUDE_HTTPLIB.search(text):
                includers.append(rel)
        self.assertEqual(includers, [WRAPPER],
                         f"include \"{WRAPPER}\" instead of <httplib.h>")
        # The scanner sees both spellings and a path prefix, and not the wrapper's own name.
        self.assertTrue(_INCLUDE_HTTPLIB.search('#include "httplib.h"'))
        self.assertTrue(_INCLUDE_HTTPLIB.search("  #  include <cpp-httplib/httplib.h>"))
        self.assertIsNone(_INCLUDE_HTTPLIB.search('#include "csrc/server/tnd_httplib.h"'))

    def test_no_cmake_target_or_python_build_takes_httplib_another_way(self):
        problems = []
        for rel in tracked_files():
            p = Path(rel)
            if p.name == "CMakeLists.txt" or p.suffix == ".cmake":
                for name, args in cmake_commands((REPO / rel).read_text(errors="replace")):
                    problems += [f"{rel}: {b}" for b in httplib_violations(name, args)]
            elif p.name in PY_BUILD_NAMES:
                if "httplib" in (REPO / rel).read_text(errors="replace"):
                    problems.append(f"{rel}: a Python package build names httplib; link "
                                    "tnd_httplib through CMake instead")
        self.assertEqual(problems, [])
        # The bug's shape is caught: a target that takes the directory and the
        # backlog itself, as tnd_node_router did before the fix.
        old = ("target_include_directories(tnd_node_router PUBLIC ${httplib_SOURCE_DIR})\n"
               "target_compile_definitions(tnd_node_router PRIVATE CPPHTTPLIB_LISTEN_BACKLOG=4096)\n"
               "# target_include_directories(x PRIVATE ${httplib_SOURCE_DIR}) is a comment\n")
        found = [b for n, a in cmake_commands(old) for b in httplib_violations(n, a)]
        self.assertEqual(len(found), 2, found)

    def test_only_bind_server_binds_an_httplib_server(self):
        binders = []
        for rel in tracked_files():
            if Path(rel).suffix not in SOURCE_SUFFIXES or rel == WRAPPER:
                continue
            if rel.startswith("tests/"):
                continue
            try:
                text = (REPO / rel).read_text(errors="replace")
            except OSError:
                continue
            if _SERVER_BIND.search(text):
                binders.append(rel)
        self.assertEqual(binders, [], "bind through tnd::http::bind_server (tnd_httplib.h), "
                         "which sets SO_REUSEADDR and never SO_REUSEPORT")

        wrapper = (REPO / WRAPPER).read_text()
        body = wrapper[wrapper.index("inline void listen_socket_options"):]
        body = body[:body.index("\n}\n")]
        self.assertIn("SO_REUSEADDR", body)
        self.assertNotIn("SO_REUSEPORT", body)
        self.assertIn("srv.set_socket_options(listen_socket_options);", wrapper)

        # The scanner sees the calls the router and the server made before the fix,
        # and not the calls that stay allowed.
        for bad in ('impl_->srv.bind_to_port(cfg_.host, cfg_.port)',
                    'srv_->bind_to_any_port(host_)',
                    'svr.listen("0.0.0.0", 8080)',
                    'srv.set_socket_options(nullptr)'):
            self.assertTrue(_SERVER_BIND.search(bad), bad)
        for ok in ('http_->listen();', '::listen(lfd, 64)', 'srv.listen_after_bind();'):
            self.assertIsNone(_SERVER_BIND.search(ok), ok)


if __name__ == "__main__":
    unittest.main()
