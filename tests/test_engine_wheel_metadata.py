"""The engine wheel's metadata, checked on CPU without building anything.

pyproject.toml names the distribution and its build backend; setup.py's helpers
decide which packages go in the wheel and its version. setup() itself never runs
here: importing setup.py only defines its helpers (setup() sits behind
``if __name__ == "__main__"``).
"""

from __future__ import annotations

import importlib.util
import sys
import sysconfig
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    try:
        import tomli as tomllib
    except ImportError:  # only the pyproject fixture needs it; it fails loudly
        tomllib = None

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pyproject() -> dict:
    if tomllib is None:
        pytest.fail("reading pyproject.toml on Python 3.10 needs tomli installed")
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)


@pytest.fixture(scope="module")
def setup_module():
    spec = importlib.util.spec_from_file_location("tnd_engine_setup", ROOT / "setup.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_distribution_name_and_dynamic_version(pyproject):
    project = pyproject["project"]
    assert project["name"] == "iturai-qix"
    # setup.py writes both: the version from git, the dependencies from the build.
    assert project["dynamic"] == ["version", "dependencies"]
    assert "version" not in project
    assert "dependencies" not in project
    assert project["requires-python"] == ">=3.10"
    # D2 is unsigned: no licence field until LICENSE lands.
    assert "license" not in project


def test_dependencies_follow_the_build(setup_module):
    """A host-only wheel links no torch and takes any. A CUDA wheel carries
    libtnd_paged_cuda.so, which loads against one torch release, so it requires
    that release and FlashInfer. Only FlashInfer is capped from above: at the newest
    release with prebuilt cu128 kernels (setup.py CUDA_DEPENDENCIES, 2026-12-03)."""
    host = setup_module.dependencies(cuda=False, torch=("2.8.0", "12.8"))
    assert "torch" in host and not any(d.startswith("flashinfer") for d in host)
    cuda = setup_module.dependencies(cuda=True, torch=("2.8.0", "12.8"))
    assert "torch==2.8.0" in cuda and "torch" not in cuda
    assert any(d.startswith("flashinfer-python>=") for d in cuda)
    # nvcc but no torch in the build environment: CMake fails that build, and
    # the metadata step before it must not invent a pin.
    assert setup_module.dependencies(cuda=True, torch=None) == host
    assert not any("<" in d for d in host)
    assert [d for d in cuda if "<" in d] == ["flashinfer-python>=0.6.13,<0.6.18"]
    # A CUDA 12 torch brings Triton 3.4.0, whose ptxas 12.8 rejects the B300
    #, so that wheel requires the 12.9 assembler. No other build does.
    assert "nvidia-cuda-nvcc-cu12==12.9.*" in cuda
    assert not any(d.startswith("nvidia-cuda-nvcc") for d in host)
    cu13 = setup_module.dependencies(cuda=True, torch=("2.11.0", "13.0"))
    assert "torch==2.11.0" in cu13 and not any(d.startswith("nvidia-cuda-nvcc") for d in cu13)
    no_cuda = setup_module.dependencies(cuda=True, torch=("2.8.0", ""))
    assert not any(d.startswith("nvidia-cuda-nvcc") for d in no_cuda)
    assert setup_module.abi_cmake_args(("2.8.0", "12.8")) == [
        "-DTND_ABI_TORCH_VERSION=2.8.0", "-DTND_ABI_CUDA=12.8", "-DTND_ABI_KEY=cu128-torch2.8",
    ]
    assert setup_module.abi_cmake_args(None) == []


def test_cuda_extra_matches_the_wheel(pyproject, setup_module):
    """`pip install iturai-qix[cuda]` asks for the same FlashInfer range a CUDA
    wheel requires (setup.py CUDA_DEPENDENCIES), so the two cannot drift."""
    extra = pyproject["project"]["optional-dependencies"]["cuda"]
    assert extra == list(setup_module.CUDA_DEPENDENCIES)


def test_flashinfer_ceiling_stays_below_0_7(setup_module):
    """0.7 has not been measured on a GPU: the ceiling may rise
    with the cu128 index, but only below 0.7."""
    from packaging.specifiers import SpecifierSet

    (dep,) = [d for d in setup_module.CUDA_DEPENDENCIES if d.startswith("flashinfer-python")]
    spec = SpecifierSet(dep[len("flashinfer-python"):])
    assert "0.6.13" in spec
    assert not any(v in spec for v in ("0.7.0", "0.7.6", "0.8.0", "1.0.0"))


def test_build_backend_is_setuptools(pyproject):
    build = pyproject["build-system"]
    assert build["build-backend"] == "setuptools.build_meta"
    reqs = " ".join(build["requires"])
    for name in ("setuptools", "wheel", "cmake", "ninja", "pybind11"):
        assert name in reqs


def test_no_pytest_section(pyproject):
    # A [tool.pytest.ini_options] table would move pytest's rootdir and options.
    assert "pytest" not in pyproject.get("tool", {})


def test_package_list_excludes_harness_and_hooks(setup_module):
    packages = setup_module.engine_packages()
    assert "tnd" in packages
    assert "tnd.models" in packages
    assert all(p == "tnd" or p.startswith("tnd.") for p in packages), packages
    assert not any(p == "tnd.harness" or p.startswith("tnd.harness.") for p in packages)
    for forbidden in setup_module.FORBIDDEN_TOP_LEVEL:
        assert not any(p == forbidden or p.startswith(forbidden + ".") for p in packages)


@pytest.mark.parametrize(
    ("describe", "commits", "expected"),
    [
        (None, 1231, "0.1.0.dev1231"),
        (None, None, "0.1.0.dev0"),
        ("v0.1.0-0-gabc1234", 9, "0.1.0"),
        ("v0.1.0-7-gabc1234", 9, "0.1.1.dev7"),
        ("vnot-a-version-3-gabc1234", 5, "0.1.0.dev5"),
    ],
)
def test_version_from_describe(setup_module, describe, commits, expected):
    # A public version only: PyPI refuses a local label (`+g<sha>`).
    assert setup_module.version_from_describe(describe, commits) == expected
    assert "+" not in expected


def test_cmake_targets(setup_module):
    # Every wheel builds the two host-only launchers.
    assert setup_module.cmake_targets(cuda=False, has_server=False) == [
        "_paged_core", "tnd-serve", "tnd-node-router",
    ]
    assert setup_module.cmake_targets(cuda=True, has_server=True) == [
        "_paged_core", "tnd-serve", "tnd-node-router", "_tnd_server", "_paged_cuda", "tnd_paged_cuda",
    ]


def test_extra_cmake_args_come_from_cmake_args(setup_module):
    """CMAKE_ARGS is split like a shell, so a quoted value with a space stays one flag.
    The release wheel turns on the gpt-oss expert GEMM this way (oss/public-release.yml)."""
    assert setup_module.extra_cmake_args({}) == []
    assert setup_module.extra_cmake_args({"CMAKE_ARGS": "  "}) == []
    assert setup_module.extra_cmake_args({"CMAKE_ARGS": "-DTND_ENABLE_FP8_GEMM=ON"}) == [
        "-DTND_ENABLE_FP8_GEMM=ON",
    ]
    assert setup_module.extra_cmake_args(
        {"CMAKE_ARGS": "-DTND_ENABLE_FP8_GEMM=ON '-DCMAKE_CUDA_FLAGS=-O3 -lineinfo'"}
    ) == ["-DTND_ENABLE_FP8_GEMM=ON", "-DCMAKE_CUDA_FLAGS=-O3 -lineinfo"]


def test_wheel_carries_the_launchers_and_profiles(setup_module):
    """`pip install` alone must give the auto-config path: tnd-serve reads
    <its directory>/../share/tnd/serving-profiles (tnd_serve_main.cpp profile_dir),
    which is <venv>/share/... for <venv>/bin/tnd-serve."""
    kwargs = setup_module.setup_kwargs()
    assert kwargs["cmdclass"]["build_scripts"] is setup_module.StageLaunchers
    for rel in setup_module.LAUNCHER_SCRIPTS:
        assert (ROOT / rel).is_file(), rel
    assert kwargs["scripts"] == list(setup_module.LAUNCHER_SCRIPTS)
    (dest, profiles), = kwargs["data_files"]
    assert dest == "share/tnd/serving-profiles"
    assert profiles and all(p.endswith(".json") and (ROOT / p).is_file() for p in profiles)
    main = (ROOT / "csrc/serve_auto/tnd_serve_main.cpp").read_text()
    assert '"share" / "tnd" / "serving-profiles"' in main


def test_a_mismatched_torch_is_refused(tmp_path):
    """tnd/abi.json names the torch the wheel's CUDA library was linked against;
    another release raises ImportError instead of a warning and eager decode."""
    spec = importlib.util.spec_from_file_location("tnd_abi", ROOT / "python/tnd/_abi.py")
    abi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(abi)
    abi.require_matching_torch("2.11.0+cu130", str(tmp_path))  # no manifest: no check
    (tmp_path / "abi.json").write_text('{"torch_version": "2.8.0", "cuda": "12.8"}')
    abi.require_matching_torch("2.8.0+cu128", str(tmp_path))
    with pytest.raises(ImportError, match=r"torch 2\.8\.0 .*torch 2\.11\.0\+cu130.*pip install torch==2\.8\.0"):
        abi.require_matching_torch("2.11.0+cu130", str(tmp_path))
    (tmp_path / "abi.json").write_text('{"torch_version": "none"}')
    abi.require_matching_torch("2.11.0", str(tmp_path))  # torch-free build


NINJA_HELP = """\
All primary targets available:

_paged_core: phony
_tnd_server: phony
all: phony
"""

MAKE_HELP = """\
The following are some of the valid targets for this Makefile:
... all (the default if no target is provided)
... clean
... _paged_core
... _tnd_server
... tnd_paged_core
"""


@pytest.mark.parametrize("help_out", [NINJA_HELP, MAKE_HELP], ids=["ninja", "make"])
def test_declared_targets_parses_both_generators(setup_module, help_out):
    declared = setup_module.declared_targets(help_out)
    assert {"_paged_core", "_tnd_server", "all"} <= declared


def test_module_patterns_use_this_interpreters_suffix(setup_module):
    """No `*` in a module pattern: a cp312 wheel must not pick up a cp313 module."""
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    for target, patterns in setup_module.TARGET_FILES.items():
        module = patterns[0]
        assert module == target + suffix
        assert "*" not in "".join(patterns)


@pytest.mark.parametrize(
    "cache, cached_program, ninja, expected",
    [
        (None, None, "/n/ninja", ["-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=/n/ninja"]),
        (None, None, None, []),
        # A Makefiles cache never gets a ninja program (`ninja: error: Makefile:5`).
        ("Unix Makefiles", "gmake", "/n/ninja", []),
        # A Makefiles cache that already holds a ninja program goes back to make.
        ("Unix Makefiles", "ninja", "/n/ninja", ["-DCMAKE_MAKE_PROGRAM=/m/gmake"]),
        # A Ninja cache from an isolated build: re-point to the ninja found now.
        ("Ninja", "ninja-dead", "/n/ninja", ["-DCMAKE_MAKE_PROGRAM=/n/ninja"]),
        ("Ninja", "ninja", None, []),
        # A Ninja cache whose ninja pip deleted, and no ninja now: start over.
        ("Ninja", "ninja-dead", None, None),
    ],
    ids=["new-ninja", "new-make", "make-cache", "make-cache-ninja", "ninja-repoint",
         "ninja-alive", "ninja-dead"],
)
def test_generator_args_follow_the_cache(setup_module, tmp_path, cache, cached_program, ninja, expected):
    if cache:
        program = tmp_path / (cached_program or "none")
        if not program.name.endswith("-dead"):
            program.write_text("")
            program.chmod(0o755)
        (tmp_path / "CMakeCache.txt").write_text(
            f"CMAKE_GENERATOR:INTERNAL={cache}\nCMAKE_MAKE_PROGRAM:FILEPATH={program}\n"
        )
    assert setup_module.generator_args(tmp_path, ninja, "/m/gmake") == expected


def test_dependencies_cover_the_llm_import_path(pyproject, setup_module):
    """`from tnd import LLM` imports transformers at module scope (tnd/llm.py),
    and loading a model needs huggingface_hub and safetensors (model_loader.py).
    A fresh venv with only numpy and torch failed with ModuleNotFoundError
    (#1081 review, #1090)."""
    for deps in (setup_module.dependencies(cuda=False, torch=None),
                 setup_module.dependencies(cuda=True, torch=("2.8.0", "12.8"))):
        names = {d.split(";")[0].split("<")[0].split(">")[0].split("=")[0].strip() for d in deps}
        assert {"numpy", "torch", "transformers", "huggingface_hub", "safetensors"} <= names
    # Only the cuda extra carries a ceiling: FlashInfer's, the same as the wheel's
    # (test_cuda_extra_matches_the_wheel).
    extras = pyproject["project"]["optional-dependencies"]
    assert not any("<" in d for k, v in extras.items() if k != "cuda" for d in v), extras


def test_sdist_carries_what_cmake_reads(setup_module, tmp_path):
    """build_ext runs `cmake -S <sdist root>`: the sdist must hold CMakeLists.txt
    and the trees it reads, or a wheel built from the sdist cannot configure.
    The wheel built from it takes its version from the sdist's PKG-INFO."""
    lines = [
        ln.split()
        for ln in (ROOT / "MANIFEST.in").read_text().splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    included = {w for ln in lines if ln[0] == "include" for w in ln[1:]}
    grafted = {w for ln in lines if ln[0] == "graft" for w in ln[1:]}
    assert {"CMakeLists.txt", "patch_tokenizers.py"} <= included
    assert {"cmake", "csrc", "include"} <= grafted
    for path in included | grafted:
        assert (ROOT / path).exists(), path

    (tmp_path / "PKG-INFO").write_text("Metadata-Version: 2.4\nName: iturai-qix\nVersion: 4.10.0+7.gabc1234\n")
    assert setup_module.sdist_version(tmp_path) == "4.10.0+7.gabc1234"
    assert setup_module.wheel_version(tmp_path) == "4.10.0+7.gabc1234"
    assert setup_module.sdist_version(tmp_path / "missing") is None
