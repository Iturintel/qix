"""Build the `iturai-qix` engine wheel: the `tnd` Python package plus its C++ modules.

The pattern is vLLM's: setuptools owns the wheel, CMake builds the native code.
`build_ext` configures CMake into setuptools' own build_temp directory
(`build/temp.<platform>-<interpreter>`, one per Python version, as vLLM's
cmake_build_ext does), builds only the named targets, and copies the shared
objects into the wheel's `tnd/` package.

Why not `cmake --install`: CMakeLists.txt installs `python/tnd` to an absolute
site-packages path (CMakeLists.txt:1592, the DEB layout), which a wheel build
cannot use. Building named targets leaves CMakeLists.txt untouched.

What ships:
  - `tnd` and every `tnd.*` package under `python/`, except `tnd.harness`
    (excluded from the open export, decision A1).
  - `tnd/_paged_core<EXT_SUFFIX>` + `tnd/libtnd_paged_core.so` (always).
  - `tnd/_tnd_server<EXT_SUFFIX>` + `tnd/libtnd_server.so` when CMake declares
    the `_tnd_server` target (it does whenever pybind11 is found).
  - `tnd/_paged_cuda<EXT_SUFFIX>` when nvcc is found and CMake declares it.
  - `tnd/libtnd_paged_cuda.so` (the torch.ops library the V4 kernels and the
    sampler load) and `tnd/abi.json` (the torch it was linked against) when
    nvcc is found. The wheel then requires exactly that torch.
  - `qix` (tnd/cli.py) as a console script, declared in pyproject.toml
    [project.scripts]: a `[project]` table makes setuptools ignore an
    `entry_points` argument here.
  - `tnd-serve`, `tnd-node-router` and `tnd-serve-launch` as wheel scripts
    (`<venv>/bin`), and the serving profiles as wheel data
    (`<venv>/share/tnd/serving-profiles`, where `tnd-serve` looks first:
    csrc/serve_auto/tnd_serve_main.cpp `profile_dir`).
  EXT_SUFFIX is the building interpreter's (e.g. `.cpython-313-x86_64-linux-gnu.so`),
  so a wheel never carries another Python version's module.
What never ships: `tnd_autowire` (its `.pth` hooks imports in every process,
D46 §5 step 5) and `transformers_tnd` (a separate integration package).

Every module, file and helper below is importable without running setup(),
so tests/test_engine_wheel_metadata.py can check the package list on a CPU box.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from collections.abc import Mapping
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext
# setuptools has no build_scripts of its own; importing setuptools first makes
# `distutils` its bundled copy, on Python 3.12 and later too.
from distutils.command.build_scripts import build_scripts  # noqa: E402

ROOT = Path(__file__).resolve().parent
PYTHON_SRC = "python"

# Packages under python/ that the wheel must not carry.
EXCLUDED_PACKAGES = ("tnd.harness", "tnd.harness.*")
# Top-level modules that sit beside tnd/ in python/ or integrations/ and must
# never reach the wheel. The test asserts none of them is in the package list.
FORBIDDEN_TOP_LEVEL = ("tnd_autowire", "transformers_tnd")
# Top-level modules beside tnd/ that the wheel does carry. qix_doctor is the
# `qix-doctor` console script; it sits outside `tnd` so it runs without
# tnd/__init__.py (numpy, the engine, the Triton probe) on a broken machine.
ENGINE_MODULES = ("qix_doctor",)

# Non-Python files that python/tnd reads from its own package directory:
#   sampling_profiles.yaml       -> tnd/sampling_profiles.py:45 (BUNDLED_REGISTRY)
#   kernels/configs/triton_*/    -> tnd/kernels/fused_moe_triton.py:941 (_CONFIG_DIR)
# csrc/serve_auto/profiles/*.json is NOT here: no module under python/tnd reads
# it. The C++ tnd-serve launcher does, so the profiles ship as wheel data
# (PROFILE_DEST below), not inside the package.
#   model_aliases.json           -> tnd/cli.py (ALIASES_FILE, the `qix run` short names)
PACKAGE_DATA = {
    "tnd": ["sampling_profiles.yaml", "model_aliases.json"],
    "tnd.kernels": ["configs/*/*.json"],
}

# The open-source release series. Its tags are `v0.*`; the DEB's internal tags
# (`v4.*`) never name a wheel. PIP_AND_DOCS_PLAN.md A1 step 4: no local
# version label (`+g<sha>`), because PyPI refuses one and a private index sorts
# it badly. The commit a wheel came from is in the CI manifest (wheels.json).
OPEN_TAG_GLOB = "v0.*"
FIRST_OPEN_RELEASE = "0.1.0"

# The launchers CMake builds. Both are host-only (no CUDA, torch or pybind11),
# so every wheel carries them. They land in the wheel's scripts: <venv>/bin.
LAUNCHER_TARGETS = ("tnd-serve", "tnd-node-router")
# Shell launchers copied from the source tree into the same place. tnd-serve
# starts each rank through tnd-serve-launch when it is on PATH
# (csrc/serve_auto/tnd_serve_main.cpp `rank_command`).
LAUNCHER_SCRIPTS = ("scripts/deb/tnd-serve-launch", "scripts/qix-serve")
# The serving profiles, and where the wheel puts them relative to the install
# prefix. tnd-serve reads <its own directory>/../share/tnd/serving-profiles
# first, which is this directory for <venv>/bin/tnd-serve.
PROFILE_SRC = "csrc/serve_auto/profiles"
PROFILE_DEST = "share/tnd/serving-profiles"

# What every wheel requires besides torch (pyproject.toml explains each one).
BASE_DEPENDENCIES = ("numpy", "transformers>=5.12", "huggingface_hub>=1.5", "safetensors")
# Added to a CUDA wheel: the decode and prefill attention kernels. The floor is
# the DEB's version (scripts/deb/postinst TND_PIN_FLASHINFER). The ceiling is the
# newest release with prebuilt kernels for torch 2.8.0's CUDA 12.8, so a default
# install gets them: on 2026-12-03 https://flashinfer.ai/whl/cu128 listed
# flashinfer-jit-cache up to 0.6.17, with none for 0.6.18, 0.6.18.post1 or 0.7.6.
# The uncapped wheel took 0.7.6 and left a node without nvcc with no FlashInfer
# kernels. Raise it when
# the cu128 index carries a newer jit-cache, and only below 0.7 until a GPU run
# measures 0.7.
# pyproject.toml's `cuda` extra and qix_doctor.py repeat this range.
CUDA_DEPENDENCIES = ("flashinfer-python>=0.6.13,<0.6.18",)
# Added to a CUDA wheel built against a CUDA 12 torch: NVIDIA's assembler, ptxas.
# torch 2.8.0 pins Triton 3.4.0, whose bundled ptxas 12.8 rejects sm_103a (B300),
# so the first Triton kernel failed and the server exited (iturai-qix
# 0.1.0 from PyPI on 1x B300, 2026-12-06). 12.9 is the first CUDA 12 release
# whose ptxas knows sm_103a, and the last CUDA 12 minor; tnd/triton_toolchain.py
# finds it in the environment without help. scripts/deb/tnd-cuda-env
# --ensure-ptxas installs the same release for the DEB. No CUDA 13 torch needs
# it: Triton 3.6 and later ship a ptxas that targets sm_103a.
PTXAS_DEPENDENCY = {"12": "nvidia-cuda-nvcc-cu12==12.9.*"}


def engine_packages(src: Path = ROOT / PYTHON_SRC) -> list[str]:
    """The packages the wheel carries: `tnd` and `tnd.*`, minus `tnd.harness`."""
    return sorted(
        find_packages(where=str(src), include=["tnd", "tnd.*"], exclude=list(EXCLUDED_PACKAGES))
    )


def _git(*args: str, root: Path = ROOT) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def version_from_describe(describe: str | None, commits: int | None) -> str:
    """Turn `git describe --tags --match 'v0.*' --long` output into a public PEP 440 version.

    `v0.1.0-0-gabc1234`  -> `0.1.0`         (on the tag)
    `v0.1.0-7-gabc1234`  -> `0.1.1.dev7`    (7 commits past it: a pre-release of the next patch)
    no tag, or a tag that is not PEP 440 -> `0.1.0.dev<commits>`, where
    `commits` is `git rev-list --count HEAD` (0 when unknown).
    """
    fallback = f"{FIRST_OPEN_RELEASE}.dev{commits or 0}"
    if not describe:
        return fallback
    m = re.fullmatch(r"v(?P<tag>.+)-(?P<n>\d+)-g(?P<sha>[0-9a-f]+)", describe)
    if not m:
        return fallback
    try:
        from packaging.version import InvalidVersion, Version
    except ImportError:  # setuptools vendors packaging
        from setuptools._vendor.packaging.version import InvalidVersion, Version
    try:
        tag = Version(m.group("tag"))
    except InvalidVersion:
        return fallback
    if tag.local or tag.is_devrelease:
        return fallback
    n = int(m.group("n"))
    if n == 0:
        return str(tag)
    major, minor, patch = (list(tag.release) + [0, 0, 0])[:3]
    return f"{major}.{minor}.{patch + 1}.dev{n}"


def sdist_version(root: Path = ROOT) -> str | None:
    """The `Version:` line of the PKG-INFO an sdist carries at its root, or None.

    An sdist has no `.git`, so a wheel built from it cannot ask git. setuptools
    wrote the version git gave into PKG-INFO when it made the sdist; reading it
    back keeps the wheel's version equal to the sdist's.
    """
    pkg_info = root / "PKG-INFO"
    if not pkg_info.is_file():
        return None
    m = re.search(r"^Version:\s*(\S+)\s*$", pkg_info.read_text(errors="replace"), re.MULTILINE)
    return m.group(1) if m else None


def wheel_version(root: Path = ROOT) -> str:
    # An unpacked sdist has PKG-INFO and no .git; git would answer for whatever
    # repository happens to enclose the unpack directory, so PKG-INFO wins.
    if not (root / ".git").exists():
        from_sdist = sdist_version(root)
        if from_sdist:
            return from_sdist
    describe = _git("describe", "--tags", "--match", OPEN_TAG_GLOB, "--long", root=root)
    count = _git("rev-list", "--count", "HEAD", root=root)
    return version_from_describe(describe, int(count) if count and count.isdigit() else None)


def cuda_compiler() -> str | None:
    """nvcc from CUDACXX, CUDA_HOME, or PATH; None means a host-only build."""
    for cand in (
        os.environ.get("CUDACXX"),
        os.path.join(os.environ["CUDA_HOME"], "bin", "nvcc") if os.environ.get("CUDA_HOME") else None,
        shutil.which("nvcc"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def build_parallel_level() -> str:
    """CMAKE_BUILD_PARALLEL_LEVEL from the environment, else the machine's core count."""
    return os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or str(os.cpu_count() or 1)


def extra_cmake_args(environ: Mapping[str, str] = os.environ) -> list[str]:
    """Extra configure flags from CMAKE_ARGS (the name scikit-build and conda use), split like a shell.

    They go last, so a flag here overrides setup.py's own. The release wheel passes
    `-DTND_ENABLE_FP8_GEMM=ON` this way (oss/public-release.yml): without it the
    gpt-oss expert GEMM (moe_grouped_gemm_w4a16_sm90) is not compiled.
    """
    return shlex.split(environ.get("CMAKE_ARGS", ""))


def cmake_targets(cuda: bool, has_server: bool) -> list[str]:
    """The targets a wheel build asks CMake for; the caller drops the undeclared ones.

    `_paged_cuda` (the torch-free module) and `tnd_paged_cuda` (the torch.ops
    library) are declared by different CMake configurations, so both are named.
    """
    targets = ["_paged_core", *LAUNCHER_TARGETS]
    if has_server:
        targets.append("_tnd_server")
    if cuda:
        targets += ["_paged_cuda", TORCH_LIB_TARGET]
    return targets


def build_torch(python: str = sys.executable) -> tuple[str, str] | None:
    """(release, CUDA series) of the torch `python` imports, e.g. ("2.8.0", "12.8").

    None when torch is missing. The CUDA series is "" for a CPU torch. Asked in
    a child process so setup.py itself never imports torch.
    """
    code = "import torch; print(torch.__version__); print(torch.version.cuda or '')"
    try:
        out = subprocess.run([python, "-c", code], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    lines = out.stdout.strip().splitlines()
    if not lines:
        return None
    return lines[0].split("+")[0], (lines[1].strip() if len(lines) > 1 else "")


def torch_cmake_prefix(python: str = sys.executable) -> str | None:
    """Where `python`'s torch keeps its CMake package (TorchConfig.cmake), or None.

    CMakeLists.txt calls find_package(Torch) and stops a CUDA build that does
    not find it (TND_REQUIRE_TORCH). Nothing there asks the interpreter, so the
    configure is told.
    """
    code = "import torch; print(torch.utils.cmake_prefix_path)"
    try:
        out = subprocess.run([python, "-c", code], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def abi_cmake_args(torch: tuple[str, str] | None) -> list[str]:
    """CMake's ABI manifest values (tnd-abi.json), taken from the build's own torch.

    CMakeLists.txt defaults them to the DEB's cu128-torch2.8 build; a wheel
    records the torch it was really linked against instead.
    """
    if not torch:
        return []
    release, cuda = torch
    args = [f"-DTND_ABI_TORCH_VERSION={release}"]
    if cuda:
        minor = ".".join(release.split(".")[:2])
        args += [f"-DTND_ABI_CUDA={cuda}", f"-DTND_ABI_KEY=cu{cuda.replace('.', '')}-torch{minor}"]
    return args


def cache_matches_environment(
    build_dir: Path, python: str, torch_prefix: str | None
) -> bool:
    """Whether a cached configure belongs to this interpreter and torch install."""
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return True
    text = cache.read_text(errors="replace")
    cached_python = cache_entry(text, "Python_EXECUTABLE")
    if cached_python and Path(cached_python).resolve() != Path(python).resolve():
        return False
    cached_python3 = cache_entry(text, "Python3_EXECUTABLE")
    if cached_python3 and Path(cached_python3).resolve() != Path(python).resolve():
        return False
    cached_prefix = cache_entry(text, "CMAKE_PREFIX_PATH")
    if torch_prefix is not None and cached_prefix != torch_prefix:
        return False
    if torch_prefix is None and cached_prefix not in (None, ""):
        return False
    if torch_prefix:
        expected_torch_dirs = {
            (Path(prefix) / "Torch").resolve()
            for prefix in torch_prefix.split(";")
            if prefix
        }
        cached_torch = cache_entry(text, "Torch_DIR")
        if cached_torch and Path(cached_torch).resolve() not in expected_torch_dirs:
            return False
    return True


def dependencies(cuda: bool, torch: tuple[str, str] | None) -> list[str]:
    """The wheel's Requires-Dist list.

    A CUDA wheel carries libtnd_paged_cuda.so, which loads only against the
    torch release it was linked to, so that wheel requires exactly that release
    and FlashInfer. When that torch is a CUDA 12 build, the wheel also requires
    a ptxas that knows the B300 (PTXAS_DEPENDENCY). A host-only wheel links no
    torch and takes any.
    """
    if cuda and torch:
        ptxas = PTXAS_DEPENDENCY.get((torch[1] or "").split(".")[0])
        return sorted([*BASE_DEPENDENCIES, f"torch=={torch[0]}", *CUDA_DEPENDENCIES,
                       *([ptxas] if ptxas else [])])
    return sorted([*BASE_DEPENDENCIES, "torch"])


def profile_files(root: Path = ROOT) -> list[str]:
    """The serving profiles, as paths relative to the source root."""
    return sorted(str(p.relative_to(root)) for p in (root / PROFILE_SRC).glob("*.json"))


# The building interpreter's extension-module suffix.
EXT_SUFFIX = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

# Files copied from the CMake build tree into the wheel's tnd/ package, per target.
# The module names carry this interpreter's exact suffix, never a `*`.
TARGET_FILES = {
    "_paged_core": ("_paged_core" + EXT_SUFFIX, "libtnd_paged_core.so"),
    "_tnd_server": ("_tnd_server" + EXT_SUFFIX, "libtnd_server.so"),
    "_paged_cuda": ("_paged_cuda" + EXT_SUFFIX,),
}
# The torch.ops library: tnd/sampler.py loads tnd/libtnd_paged_cuda.so first.
TORCH_LIB_TARGET = "tnd_paged_cuda"
TORCH_LIB_FILE = "libtnd_paged_cuda.so"
# CMake writes the ABI manifest at configure time when the torch library is
# built; the wheel carries it as tnd/abi.json (read by tnd/_abi.py).
ABI_MANIFEST_BUILT = "tnd-abi.json"
ABI_MANIFEST = "abi.json"


class CMakeExtension(Extension):
    """A placeholder: CMake builds the code, so setuptools gets no sources."""

    def __init__(self, name: str) -> None:
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    def run(self) -> None:
        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext: Extension) -> None:
        # setuptools' per-platform, per-interpreter directory, so a cp312 and a
        # cp313 build in one checkout never share a CMake cache or a module.
        build_dir = Path(self.build_temp).resolve()
        build_dir.mkdir(parents=True, exist_ok=True)
        nvcc = cuda_compiler()
        build_torch_info = build_torch() if nvcc else None
        torch_prefix = torch_cmake_prefix() if nvcc else None
        if not cache_matches_environment(build_dir, sys.executable, torch_prefix):
            print(
                f"setup.py: {build_dir} belongs to another Python or torch installation; "
                "deleting it and configuring again",
                file=sys.stderr,
            )
            shutil.rmtree(build_dir)
            build_dir.mkdir(parents=True)
        args = [
            "cmake", "-S", str(ROOT), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DTND_BUILD_TESTS=OFF",
            f"-DPython_EXECUTABLE={sys.executable}",
            # The copied .so files find each other in tnd/, not in the build directory.
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            "-DCMAKE_INSTALL_RPATH=$ORIGIN",
            # Link every dependency statically. xxHash's CMAKE_DEPENDENT_OPTION
            # writes BUILD_SHARED_LIBS:INTERNAL=ON into the cache after abseil
            # is configured, so without this a second configure of the same
            # directory builds abseil as shared libabsl_*.so. A linkage choice
            # for the build, not an engine value.
            "-DBUILD_SHARED_LIBS=OFF",
        ]
        ninja = shutil.which("ninja")
        make = shutil.which("gmake") or shutil.which("make")
        gen = generator_args(build_dir, ninja, make)
        if gen is START_OVER:
            # The cache's generator has no program here and FetchContent's
            # sub-build caches keep that generator too, so `--fresh` is not
            # enough: delete this interpreter's build directory and start over.
            print(f"setup.py: {build_dir} was configured for a build tool that is gone; "
                  "deleting it and configuring again", file=sys.stderr)
            shutil.rmtree(build_dir)
            build_dir.mkdir(parents=True)
            gen = generator_args(build_dir, ninja, make)
        args += gen
        if nvcc:
            # No arch list here: cmake/TndPackagingContracts.cmake resolves it
            # from the toolkit, so the wheel pins nothing.
            args.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
            args += abi_cmake_args(build_torch_info)
            if torch_prefix:
                args.append(f"-DCMAKE_PREFIX_PATH={torch_prefix}")
        else:
            args.append("-DTND_DISABLE_CUDA=ON")
        args += extra_cmake_args()
        subprocess.run(args, check=True)

        help_out = subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "help"],
            check=True, capture_output=True, text=True,
        ).stdout
        declared = declared_targets(help_out)
        targets = cmake_targets(cuda=bool(nvcc), has_server="_tnd_server" in declared)
        # The launchers are kept whatever the list says: CMakeLists.txt declares
        # them unconditionally, and Ninja's `help` names only phony targets, so an
        # executable (whose target is its own output file) is not in it.
        targets = [t for t in targets if t in declared or t in LAUNCHER_TARGETS]
        if "_paged_core" not in targets:
            raise RuntimeError("CMake declared no _paged_core target: pybind11 was not found")

        env = dict(os.environ, CMAKE_BUILD_PARALLEL_LEVEL=build_parallel_level())
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", *targets], check=True, env=env
        )

        dest = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        dest.mkdir(parents=True, exist_ok=True)
        if TORCH_LIB_TARGET not in targets:
            for stale in (TORCH_LIB_FILE, ABI_MANIFEST):
                (dest / stale).unlink(missing_ok=True)
        for target in targets:
            for pattern in TARGET_FILES.get(target, ()):
                found = sorted(p for p in build_dir.glob(pattern) if p.is_file())
                if not found:
                    raise RuntimeError(f"{target}: no {pattern} in {build_dir}")
                for path in found:
                    shutil.copy2(path.resolve(), dest / path.name)
        if TORCH_LIB_TARGET in targets:
            # The library and its manifest travel together: tnd/_abi.py refuses
            # a torch the library was not linked against, and needs the manifest
            # to know which one that is.
            for built, name in ((TORCH_LIB_FILE, TORCH_LIB_FILE), (ABI_MANIFEST_BUILT, ABI_MANIFEST)):
                src = build_dir / built
                if not src.is_file():
                    raise RuntimeError(f"{TORCH_LIB_TARGET}: no {built} in {build_dir}")
                shutil.copy2(src.resolve(), dest / name)
        bundle_build_tree_libs(dest, build_dir)


class StageLaunchers(build_scripts):
    """Put the launchers in setuptools' scripts directory, from where they reach <venv>/bin.

    setuptools' own build_scripts reads each script as text to rewrite a Python
    shebang, which fails on a compiled binary, so this copies the files as they
    are. `build` runs build_ext before build_scripts, so the binaries exist.
    """

    def run(self) -> None:
        build_temp = Path(self.get_finalized_command("build_ext").build_temp).resolve()
        out = Path(self.build_dir)
        out.mkdir(parents=True, exist_ok=True)
        sources = [build_temp / target for target in LAUNCHER_TARGETS]
        sources += [ROOT / rel for rel in LAUNCHER_SCRIPTS]
        for src in sources:
            if not src.is_file():
                raise RuntimeError(f"launcher {src.name}: no file at {src}")
            shutil.copy2(src.resolve(), out / src.name)
            (out / src.name).chmod(0o755)

    def get_source_files(self) -> list[str]:
        return list(LAUNCHER_SCRIPTS)


def cache_entry(cache_text: str, name: str) -> str | None:
    """The value of `name` in a CMakeCache.txt (`NAME:TYPE=value`), or None."""
    m = re.search(rf"^{re.escape(name)}:[A-Za-z]+=(.*)$", cache_text, re.MULTILINE)
    return m.group(1).strip() if m else None


def _alive(program: str | None) -> bool:
    return bool(program) and os.path.isfile(program) and os.access(program, os.X_OK)


def _is_ninja(program: str | None) -> bool:
    return bool(program) and os.path.basename(program).startswith("ninja")


# generator_args' answer when the build directory cannot be reused.
START_OVER = None


def generator_args(build_dir: Path, ninja: str | None, make: str | None) -> list[str] | None:
    """Generator arguments for one configure of `build_dir`, given the ninja and make found.

    A cache keeps the generator of its first configure (CMake refuses to change
    it, and so does every FetchContent sub-build cache under `_deps/`), and the
    cached CMAKE_MAKE_PROGRAM must be a program of that generator:
      - no cache: `-G Ninja` and that ninja when ninja is found, else nothing
        (CMake's default, Unix Makefiles);
      - a Ninja cache: the ninja found now, because an isolated pip build caches
        a ninja inside pip's build environment and pip deletes it; nothing if
        none is found and the cached ninja still exists; else START_OVER;
      - a Unix Makefiles cache: nothing while the cached program is a live make;
        if it is a ninja (`cmake --build` then fails with `ninja: error:
        Makefile:5`) or gone, the make found now; else START_OVER;
      - any other generator: nothing.
    START_OVER (None) means the directory has to be deleted and configured anew.
    """
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return ["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"] if ninja else []
    text = cache.read_text(errors="replace")
    generator = cache_entry(text, "CMAKE_GENERATOR")
    cached = cache_entry(text, "CMAKE_MAKE_PROGRAM")
    if generator == "Ninja":
        if ninja:
            return [f"-DCMAKE_MAKE_PROGRAM={ninja}"]
        return [] if _alive(cached) and _is_ninja(cached) else START_OVER
    if generator == "Unix Makefiles":
        if _alive(cached) and not _is_ninja(cached):
            return []
        return [f"-DCMAKE_MAKE_PROGRAM={make}"] if make else START_OVER
    return []


def declared_targets(help_out: str) -> set[str]:
    """Target names from `cmake --build <dir> --target help`, for either generator.

    Ninja prints `_paged_core: phony`; Unix Makefiles prints `... _paged_core`.
    The generator depends on whether ninja was on PATH at the first configure,
    and a reused build directory keeps the generator of that first configure, so
    both forms must parse.
    """
    names = set()
    for line in help_out.splitlines():
        m = re.match(r"^\.\.\. ([A-Za-z0-9_.\-]+)", line) or re.match(
            r"^([A-Za-z0-9_.\-]+):", line
        )
        if m:
            names.add(m.group(1))
    return names


def missing_libs(lib: Path) -> set[str]:
    """Names `ldd` reports as `not found` for one shared object."""
    out = subprocess.run(["ldd", str(lib)], capture_output=True, text=True).stdout
    return {
        line.split("=>")[0].strip()
        for line in out.splitlines()
        if "=> not found" in line
    }


def bundle_build_tree_libs(dest: Path, build_dir: Path) -> list[str]:
    """Copy into `dest` every shared library the copied modules need that the build tree made.

    A safety net. The configure passes -DBUILD_SHARED_LIBS=OFF, so abseil and
    the other dependencies link statically and this normally copies nothing.
    If a dependency still builds a shared library the modules link, the copy
    carries RUNPATH `$ORIGIN` (from CMAKE_BUILD_WITH_INSTALL_RPATH), so it
    resolves beside the modules in tnd/. A name that is missing and that the
    build tree did not make (a system library) is left alone; the import check
    after install finds it.
    """
    index: dict[str, Path] = {}
    for path in build_dir.rglob("*.so*"):
        if path.is_file() and dest not in path.parents:
            index.setdefault(path.name, path)
    copied: list[str] = []
    while True:
        wanted = set()
        for lib in dest.glob("*.so"):
            wanted |= missing_libs(lib)
        new = sorted(n for n in wanted if n in index and not (dest / n).exists())
        if not new:
            return copied
        for name in new:
            shutil.copy2(index[name].resolve(), dest / name)
            copied.append(name)


def setup_kwargs() -> dict:
    cuda = bool(cuda_compiler())
    return dict(
        version=wheel_version(),
        package_dir={"": PYTHON_SRC},
        packages=engine_packages(),
        py_modules=list(ENGINE_MODULES),
        package_data=PACKAGE_DATA,
        include_package_data=False,
        install_requires=dependencies(cuda, build_torch() if cuda else None),
        ext_modules=[CMakeExtension("tnd._paged_core")],
        # Non-empty so setuptools runs build_scripts; StageLaunchers adds the binaries.
        scripts=list(LAUNCHER_SCRIPTS),
        data_files=[(PROFILE_DEST, profile_files())],
        cmdclass={"build_ext": CMakeBuild, "build_scripts": StageLaunchers},
        zip_safe=False,
    )


if __name__ == "__main__":
    setup(**setup_kwargs())
