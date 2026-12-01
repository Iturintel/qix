#!/usr/bin/env python3
"""The core set: read tests/CORE_SET.json, run only those tests, or say which component owns a path.

  local   [--changed] [--base REF] [--build-dir DIR]   build what is needed and run the core set on THIS machine
  run     --build-dir DIR [--only gtest|pytest]        run the listed gtests (per binary) and pytest files; no build
  owners  PATH...                                      print the components that own each path (used by the Stop hook)
  list                                                 print every component with its tests

`local` is the engineer's command. It is the same set CI runs (.github/workflows/core-tests.yml), so a green local
run means a green Core Tests run. With --changed it runs only the components that own a file you changed.

Exit codes: 0 all passed, 1 a test failed, 2 setup error (manifest, missing tool, binary or test).
A pytest file that SKIPS counts as a failure: a skipped core test is a test that did not run.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests" / "CORE_SET.json"
GTEST_BINARIES = ("tnd_paged_core_tests", "tnd_serve_auto_tests", "tnd_convoy_tests")
DEFAULT_BUILD_DIR = "build-core"
# `3 passed, 1 skipped in 0.4s` or `1 skipped in 0.01s`
_SKIPPED = re.compile(r"\b(\d+) skipped\b")
_GTEST_OK = re.compile(r"^\[\s+OK\s+\]\s+(\S+)", re.M)
_GTEST_FAIL = re.compile(r"^\[\s+FAILED\s+\]\s+(\S+?)(?:,|\s|$)", re.M)


def load(path: Path = MANIFEST) -> List[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    comps = data["components"]
    names = [c["name"] for c in comps]
    if len(names) != len(set(names)):
        raise ValueError("duplicate component name in CORE_SET.json")
    for c in comps:
        if c.get("gtest") and c.get("binary") not in GTEST_BINARIES:
            raise ValueError(f"{c['name']}: binary must be one of {GTEST_BINARIES}, got {c.get('binary')!r}")
        if not c.get("owns"):
            raise ValueError(f"{c['name']}: 'owns' is empty")
    return comps


def owners(path: str, comps: Sequence[dict]) -> List[str]:
    """Components whose `owns` globs match the repo-relative path. fnmatch's `*` crosses `/`."""
    return [c["name"] for c in comps if any(fnmatch.fnmatchcase(path, g) for g in c["owns"])]


def select(comps: Sequence[dict], changed: Iterable[str]) -> List[dict]:
    """The components a change touches: one that owns a changed path, or whose own Python test changed.

    A changed gtest source (tests/*.cpp) cannot be mapped to one component, because the manifest names cases and
    not files, so any changed tests/*.cpp selects every component that has gtests. Changing the manifest or
    this script selects everything."""
    files = list(changed)
    if "tests/CORE_SET.json" in files or "scripts/core_set.py" in files:
        return list(comps)
    cpp_test_changed = any(f.startswith("tests/") and f.endswith(".cpp") for f in files)
    out = []
    for c in comps:
        owned = any(owners(f, [c]) for f in files)
        own_test = any(f in c.get("pytest", []) for f in files)
        if owned or own_test or (cpp_test_changed and c.get("gtest")):
            out.append(c)
    return out


def gtest_filters(comps: Sequence[dict]) -> Dict[str, str]:
    """binary -> 'A.x:B.y' (a gtest filter joining every listed case for that binary)."""
    by_bin: Dict[str, List[str]] = {}
    for c in comps:
        for case in c.get("gtest", []):
            by_bin.setdefault(c["binary"], []).append(case)
    return {b: ":".join(cases) for b, cases in by_bin.items()}


def pytest_files(comps: Sequence[dict]) -> List[str]:
    seen: List[str] = []
    for c in comps:
        for f in c.get("pytest", []):
            if f not in seen:
                seen.append(f)
    return seen


def pytest_targets(comps: Sequence[dict]) -> List[str]:
    """CMake targets the Python core tests import (`pytest_targets`), e.g. `_tnd_server`."""
    seen: List[str] = []
    for c in comps:
        for t in c.get("pytest_targets", []):
            if t not in seen:
                seen.append(t)
    return seen


# The variables with which git tells a child process WHICH repository to act on (`git rev-parse --local-env-vars`).
# git sets GIT_DIR and GIT_INDEX_FILE for a hook, and `.githooks/pre-push` runs this script. A test that builds a
# throwaway repository (`git init` in a temp dir, then `git commit`, `git checkout -b feat`) inherits them, and
# its commands then act on the engineer's repository instead of the temp dir. Seen 2026-11-26 on
# `claude/kv-safety-loopback`: a push that changed tests/CORE_SET.json (so every component ran) left the work
# branch one fixture commit ahead, HEAD on a new branch `feat`, and the index replaced.
_GIT_LOCAL_ENV = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_CONFIG", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT",
    "GIT_OBJECT_DIRECTORY", "GIT_DIR", "GIT_WORK_TREE", "GIT_IMPLICIT_WORK_TREE", "GIT_GRAFT_FILE",
    "GIT_INDEX_FILE", "GIT_NO_REPLACE_OBJECTS", "GIT_REPLACE_REF_BASE", "GIT_PREFIX", "GIT_SHALLOW_FILE",
    "GIT_COMMON_DIR", "GIT_NAMESPACE", "GIT_INTERNAL_SUPER_PREFIX",
)


def _env(build_dir: Optional[Path] = None) -> Dict[str, str]:
    # The Python core tests import `tnd` from python/ without an install.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "python"), os.environ.get("PYTHONPATH", "")]))
    # A test that imports a built module (`pytest_targets`) finds it in TND_BUILD_DIR, the tests' existing convention.
    if build_dir is not None:
        env["TND_BUILD_DIR"] = str(build_dir)
    # A test never inherits the repository of the hook that started it (see _GIT_LOCAL_ENV).
    for name in _GIT_LOCAL_ENV:
        env.pop(name, None)
    return env


def _run(cmd: Sequence[str], cwd: Path, build_dir: Optional[Path] = None) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), cwd=str(cwd), capture_output=True, text=True, env=_env(build_dir))


# ---------------------------------------------------------------------------------------------- running tests


def run_gtests(build_dir: Path, comps: Sequence[dict], echo: bool = True) -> Tuple[int, Dict[str, bool]]:
    """(exit code, {'Suite.Case': passed}). 2 = a binary is missing or a listed name matched no test."""
    rc = 0
    results: Dict[str, bool] = {}
    for binary, flt in gtest_filters(comps).items():
        exe = build_dir / binary
        if not exe.is_file():
            print(f"core-set: {exe} is missing (build the target {binary})", file=sys.stderr)
            return 2, results
        # --gtest_filter matching nothing exits 0 with "0 tests ran": count what ran against what was asked.
        asked = flt.count(":") + 1
        proc = _run([str(exe), f"--gtest_filter={flt}", "--gtest_color=no"], ROOT)
        if echo:
            sys.stdout.write(proc.stdout)
            sys.stderr.write(proc.stderr)
        for name in _GTEST_OK.findall(proc.stdout):
            results[name] = True
        for name in _GTEST_FAIL.findall(proc.stdout):
            results[name] = False
        ran = re.search(r"\[==========\] (\d+) tests? from .* ran", proc.stdout)
        n = int(ran.group(1)) if ran else 0
        if proc.returncode != 0:
            rc = max(rc, 1)
        elif n != asked:
            print(f"core-set: {binary}: asked for {asked} tests, {n} ran. A name in CORE_SET.json is stale.",
                  file=sys.stderr)
            rc = max(rc, 2)
    return rc, results


def run_pytests(comps: Sequence[dict], echo: bool = True,
                build_dir: Optional[Path] = None) -> Tuple[int, List[str]]:
    """(exit code, files with a failure). A skip fails the run."""
    files = pytest_files(comps)
    if not files:
        return 0, []
    missing = [f for f in files if not (ROOT / f).is_file()]
    if missing:
        print(f"core-set: missing pytest file(s): {', '.join(missing)}", file=sys.stderr)
        return 2, []
    proc = _run([sys.executable, "-m", "pytest", "-q", "-rsf", "-p", "no:cacheprovider", *files], ROOT, build_dir)
    if echo:
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
    failed = sorted({m.split("::")[0] for m in re.findall(r"^FAILED (\S+)", proc.stdout, re.M)})
    if proc.returncode != 0:
        return 1, failed
    skipped = _SKIPPED.search(proc.stdout)
    if skipped and int(skipped.group(1)) > 0:
        print(f"core-set: {skipped.group(1)} core test(s) skipped. A skipped core test did not run.", file=sys.stderr)
        return 1, failed
    return 0, failed


# ---------------------------------------------------------------------------------------------- local run


def changed_files(base: Optional[str] = None) -> List[str]:
    """Paths changed in the working tree, untracked, and (when a base ref exists) in this branch's commits."""
    def git(*a: str) -> str:
        p = subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)
        return p.stdout if p.returncode == 0 else ""
    files = set(git("diff", "--name-only", "HEAD").split("\n"))
    files |= set(git("ls-files", "--others", "--exclude-standard").split("\n"))
    for ref in ([base] if base else []) + ["origin/develop"]:
        if ref and git("rev-parse", "--verify", "--quiet", ref).strip():
            files |= set(git("diff", "--name-only", f"{ref}...HEAD").split("\n"))
            break
    return sorted(f for f in files if f)


def install_hint() -> str:
    system = platform.system()
    if system == "Darwin":
        return "macOS: brew install cmake ninja ccache"
    if system == "Windows":
        return ("Windows: run this from WSL2 (Ubuntu), with the repository cloned inside the WSL filesystem "
                "(not /mnt/c), then: sudo apt install cmake ninja-build ccache g++")
    return "Linux: sudo apt install cmake ninja-build ccache g++   (or your distribution's equivalents)"


def have_torch(python: str = sys.executable) -> bool:
    return subprocess.run([python, "-c", "import torch"], capture_output=True).returncode == 0


def torch_python_candidates(env: Optional[Dict[str, str]] = None) -> List[str]:
    """Interpreters to try, in order, when the running one has no torch: $TND_PYTHON, the active virtualenv
    ($VIRTUAL_ENV), then a `.venv` or `venv` in the repository. The pre-push hook calls plain `python3`, which on
    many machines is a system Python without torch; the core tests then never ran."""
    env = os.environ if env is None else env
    found: List[str] = []
    if env.get("TND_PYTHON"):
        found.append(env["TND_PYTHON"])
    if env.get("VIRTUAL_ENV"):
        found.append(os.path.join(env["VIRTUAL_ENV"], "bin", "python"))
    found += [str(ROOT / d / "bin" / "python") for d in (".venv", "venv")]
    out: List[str] = []
    for cand in found:
        if cand not in out and os.path.isfile(cand) and os.access(cand, os.X_OK):
            out.append(cand)
    return out


def find_torch_python() -> Optional[str]:
    """The first candidate interpreter that imports torch, or None."""
    for cand in torch_python_candidates():
        if have_torch(cand):
            return cand
    return None


def ensure_build(build_dir: Path, binaries: Sequence[str], py_targets: Sequence[str] = ()) -> int:
    """Configure once, then build only the needed targets. Incremental: a second run rebuilds what changed.

    `py_targets` are pybind modules (`pytest_targets`). CMake declares them only when pybind11 was importable at
    configure time, so a build dir configured before pybind11 was installed lacks them: reconfigure once, then retry."""
    if not shutil.which("cmake"):
        print(f"core-set: cmake is not installed. {install_hint()}", file=sys.stderr)
        return 2
    gen = ["-G", "Ninja"] if shutil.which("ninja") else []
    launcher = ["-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"] if shutil.which("ccache") else []
    if not (build_dir / "CMakeCache.txt").is_file():
        print(f"core-set: first run: configuring {build_dir} (downloads abseil, xxHash, GoogleTest; needs network)",
              flush=True)
        cfg = subprocess.run(["cmake", *gen, "-S", str(ROOT), "-B", str(build_dir),
                              "-DTND_BUILD_TESTS=ON", "-DTND_DISABLE_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release",
                              "-DCMAKE_POLICY_VERSION_MINIMUM=3.5", *launcher])
        if cfg.returncode != 0:
            print("core-set: cmake configure failed (output above)", file=sys.stderr)
            return 2
    targets = [*binaries, *py_targets]
    print(f"core-set: building {', '.join(targets)} (incremental)", flush=True)
    jobs = str(os.cpu_count() or 2)
    bld = subprocess.run(["cmake", "--build", str(build_dir), "-j", jobs, "--target", *targets])
    if bld.returncode != 0 and py_targets:
        subprocess.run(["cmake", "-S", str(ROOT), "-B", str(build_dir)])
        bld = subprocess.run(["cmake", "--build", str(build_dir), "-j", jobs, "--target", *targets])
    if bld.returncode != 0:
        hint = (f" {', '.join(py_targets)} needs pybind11 at configure time: pip install pybind11"
                if py_targets else "")
        print(f"core-set: build failed (output above).{hint}", file=sys.stderr)
        return 2
    return 0


def local(args: argparse.Namespace, comps: List[dict]) -> int:
    t0 = time.monotonic()
    chosen = select(comps, changed_files(args.base)) if args.changed else list(comps)
    if not chosen:
        print("core-set: no changed file belongs to a core component; nothing to run.")
        return 0
    if pytest_files(chosen) and not have_torch() and not os.environ.get("TND_CORE_SET_REEXEC"):
        other = find_torch_python()
        if other:
            print(f"core-set: {sys.executable} has no torch; re-running with {other}", flush=True)
            os.environ["TND_CORE_SET_REEXEC"] = "1"
            os.execv(other, [other, str(Path(__file__).resolve()), *sys.argv[1:]])
    build_dir = (ROOT / args.build_dir).resolve()
    need_bins = sorted({c["binary"] for c in chosen if c.get("gtest")})
    py_targets = pytest_targets(chosen)
    if need_bins or py_targets:
        rc = ensure_build(build_dir, need_bins, py_targets)
        if rc:
            return rc
    t_build = time.monotonic()
    g_rc, g_res = run_gtests(build_dir, chosen, echo=False) if need_bins else (0, {})
    t_g = time.monotonic()
    py_files = pytest_files(chosen)
    if py_files and not have_torch():
        print(f"core-set: torch is not installed in {sys.executable}, and the Python core tests need it. No other "
              "interpreter with torch was found ($TND_PYTHON, $VIRTUAL_ENV, ./.venv, ./venv).\n"
              "  pip install torch==2.8.0 pytest pytest-timeout numpy --extra-index-url "
              "https://download.pytorch.org/whl/cpu\n"
              "  or point TND_PYTHON at a Python that has them.", file=sys.stderr)
        return 2
    p_rc, p_failed = run_pytests(chosen, echo=False, build_dir=build_dir) if py_files else (0, [])
    t_end = time.monotonic()

    print(f"\n{'component':24} {'gtest':>9} {'pytest':>8}  status")
    for c in chosen:
        cases = c.get("gtest", [])
        g_ok = sum(1 for k in cases if g_res.get(k) is True)
        g_bad = [k for k in cases if g_res.get(k) is not True]
        p_bad = [f for f in c.get("pytest", []) if f in p_failed or (p_rc and not p_failed)]
        status = "ok" if not g_bad and not p_bad else "FAILED " + ", ".join(g_bad + p_bad)
        print(f"{c['name']:24} {f'{g_ok}/{len(cases)}':>9} {str(len(c.get('pytest', []))) + ' file(s)':>8}  {status}")
    print(f"\nbuild {t_build - t0:.0f}s, gtests {t_g - t_build:.1f}s, pytest {t_end - t_g:.1f}s, "
          f"total {t_end - t0:.0f}s on {platform.system()} {platform.machine()}")
    rc = max(g_rc, p_rc)
    if rc:
        print("core-set: FAILED. Re-run one file for detail: python3 -m pytest -x <file>, or "
              f"{build_dir}/<binary> --gtest_filter=<Suite.Case>", file=sys.stderr)
    return rc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lo = sub.add_parser("local")
    lo.add_argument("--changed", action="store_true", help="only components that own a changed file")
    lo.add_argument("--base", default=None, help="base ref for --changed (default origin/develop)")
    lo.add_argument("--build-dir", default=DEFAULT_BUILD_DIR)
    r = sub.add_parser("run")
    r.add_argument("--build-dir", default="build")
    r.add_argument("--only", choices=("gtest", "pytest"))
    o = sub.add_parser("owners")
    o.add_argument("paths", nargs="+")
    sub.add_parser("list")
    args = ap.parse_args(argv)
    try:
        comps = load()
    except (OSError, ValueError, KeyError) as exc:
        print(f"core-set: manifest error: {exc}", file=sys.stderr)
        return 2
    if args.cmd == "owners":
        for p in args.paths:
            print(f"{p}\t{','.join(owners(p, comps)) or '-'}")
        return 0
    if args.cmd == "list":
        for c in comps:
            print(f"{c['name']:24} {len(c['gtest'])} gtest, {len(c['pytest'])} pytest")
        return 0
    if args.cmd == "local":
        return local(args, comps)
    rc = 0
    if args.only in (None, "gtest"):
        rc = max(rc, run_gtests((ROOT / args.build_dir).resolve(), comps)[0])
    if args.only in (None, "pytest"):
        rc = max(rc, run_pytests(comps, build_dir=(ROOT / args.build_dir).resolve())[0])
    return rc


if __name__ == "__main__":
    sys.exit(main())
