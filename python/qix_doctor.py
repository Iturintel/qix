"""`qix-doctor`: check this machine for serving and name the fix for each problem.

Each check prints PASS, WARN or FAIL, what it found, and for a WARN or FAIL one
line that says what to do. The exit code is 0 when no check failed and 1 when
one did, so a script or a container entrypoint can gate on it.

The checks:

  OS and CPU        Linux on x86_64
  glibc             2.28 or newer (the wheel's tag is manylinux_2_28)
  engine modules    tnd._paged_core loads in this Python
  NVIDIA driver     present, and new enough for the CUDA series in abi.json (WARN between the CUDA
                    minor-version compatibility floor, 525.60.13 for 12.x, and the series' own floor;
                    a Blackwell GPU needs the CUDA 12.8 driver, 570, either way)
  GPUs              every GPU runs this build's kernels and is compute capability 8.0 or newer
                    (WARN for a covered card no qix run is recorded on, e.g. 8.6)
  Python            3.10 or newer
  torch             exactly the release abi.json names
  FlashInfer        installed, at least the wheel's floor (WARN at 0.7 or later: not supported yet;
                    WARN with no flashinfer-jit-cache, no flashinfer-cubin and no nvcc)
  nvcc              found (WARN only: FlashInfer may compile a kernel at first start)
  FlashInfer kernels  FAIL when the server would refuse to start: no prebuilt kernels and no nvcc
                    (asks tnd.flashinfer_toolchain.startup_check; skipped when this build has none)
  NVRTC             torch's run-time compiler can target every GPU (WARN only: asks tnd.nvrtc_toolchain.check;
                    `--fix` installs nvidia-cuda-nvrtc-cu12>=12.9 with --no-deps and checks again;
                    the NVRTC 12.8 that torch 2.8.0 installs does not know the B300; skipped with no GPU)
  C toolchain       a C compiler (CC, gcc or clang) and Python.h. FAIL without them: Triton builds its launcher
                    with them, the server refuses to start (tnd.triton_toolchain.require_launcher)
  C++ compiler      the compilers FlashInfer 0.6.17 runs to build a kernel at first start preprocess C++: nvcc's
                    host compiler (CC when set, else NVCC_CCBIN, else gcc) and CXX (else c++). WARN only;
                    a gcc without cc1plus, as on a host without g++, does not count
  /dev/shm          1 GiB or more when there is more than one GPU
  disk              free space where the weights go (HF_HUB_CACHE, else HF_HOME/hub) and under QIX_CACHE_DIR
  model             with --model: the checkpoint's size against total GPU memory

The doctor must run on a broken machine, so it is a top-level module and not
part of the `tnd` package: importing `tnd` runs tnd/__init__.py, which imports
numpy, loads the engine and probes Triton. This module imports only the
standard library at module level, and `tnd` only inside `_engine_error`, `_kernels` and `_nvrtc`. It reads package versions from their
metadata and never imports torch or FlashInfer; NVML (pynvml) and
huggingface_hub are imported inside the function that uses them, each behind a
fallback (nvidia-smi; no size estimate).

`gather_facts()` reads the machine and `run_checks(facts)` judges it, so the
tests build a `Facts` by hand and fake any machine.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from typing import Callable, Dict, List, Optional, Sequence, Tuple

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
# qix serves on NVIDIA GPUs only; there is no CPU fallback (operator decision, small-GPU audit 2026-12-16).
CPU_ONLY = "CPU-only hosts are not supported: qix needs an NVIDIA GPU"
GIB = 1 << 30

# Compute capabilities the engine has kernels for: A100, L40S, H100/H200, B200, B300, and since
# the RTX 50-series / RTX PRO 6000 Blackwell (12.0). This says which GPUs qix can have code
# for; whether THIS build has it is `build_covers` on abi.json's cuda_archs, so a build without 120
# still fails a 12.0 card, with a rebuild fix rather than "qix has no kernels for it".
#
# SUPPORTED_CAPS is the MEASURED list: a card on it passes. A card off it passes the GPUs check with a
# WARN when the build's own code runs on it (`build_covers`; e.g. 8.6 runs the sm_80 SASS, the same rule
# scripts/deb/tnd-abi-activate applies), because no engine run on it is recorded (audit BLD-1).
SUPPORTED_CAPS: Tuple[Tuple[int, int], ...] = ((8, 0), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0))
# The same list as an architecture list, for `build_covers` when this install has no abi.json.
SUPPORTED_ARCHS = ";".join(f"{a}{b}" for a, b in SUPPORTED_CAPS)
# The oldest major qix runs on: the lowest measured one (8.0, A100). Below it there is no bf16
# tensor-core MMA (PTX `mma.sync ... .bf16` needs sm_80), so a 7.x card is refused outright.
MIN_MAJOR = min(SUPPORTED_CAPS)[0]
SUPPORTED_NAMES = ("A100, L4, L40S, H100, H200, B200, B300 or an RTX 50-series / RTX PRO 6000 Blackwell "
                   "(compute capability 8.0, 8.9, 9.0, 10.0, 10.3 or 12.0)")
# Well-known GPUs off the measured list, named in a refusal or warning so the reader recognises theirs.
GPU_CLASS_HINTS = {(6, 0): "P100", (7, 0): "V100", (7, 5): "T4 or RTX 20xx",
                   (8, 6): "A10, A40, RTX A6000 or RTX 30xx", (12, 1): "DGX Spark GB10"}

# The oldest driver branch for each CUDA series (NVIDIA's CUDA release notes, table 3). Below it the
# toolkit is not fully supported; the build may still run under minor-version compatibility (below).
DRIVER_FLOOR = {"12.4": 550, "12.5": 555, "12.6": 560, "12.8": 570, "12.9": 575, "13.0": 580}
# The oldest driver that runs any build of a CUDA major series under CUDA minor-version compatibility
# (NVIDIA's CUDA Toolkit release notes, table 2 "CUDA Toolkit and Minimum Required Driver Version for
# CUDA Minor Version Compatibility": CUDA 12.x >= 525.60.13, CUDA 13.x >= 580; also the 525 cited in
# scripts/bench-node.sh for cu129 builds on a 12.x driver). Between it and DRIVER_FLOOR the doctor
# WARNs: TND on a 535 or 550 driver is UNMEASURED (audit BLD-4; to measure: one A100 or L4 run on R535
# or R550 covering prefill, decode and the FlashInfer JIT path).
MINOR_COMPAT_FLOOR = {12: (525, 60, 13), 13: (580,)}
# GPUs whose architecture first appears in a CUDA series: the driver must be at least that series'
# floor, compatibility or not. Keyed by the full compute capability, since a minor can be newer than
# its major: sm_100 and sm_120 are new in CUDA 12.8 (B200, RTX 50-series: R570), sm_103 and sm_121
# in CUDA 12.9 (B300, DGX Spark GB10: R575) (CUDA release notes; README.md "CUDA >= 12.9" for sm_103).
ARCH_FIRST_CUDA = {(10, 0): "12.8", (10, 3): "12.9", (12, 0): "12.8", (12, 1): "12.9"}
# The published wheel's series: assumed when this install has no abi.json.
DEFAULT_CUDA = "12.8"

# debian/control: the DEB that installs the `tnd` package without a pip distribution.
DEB_PACKAGE = "tensor-native-driver"

MIN_GLIBC = (2, 28)
MIN_PYTHON = (3, 10)
# setup.py CUDA_DEPENDENCIES: the range a CUDA wheel requires (tests/test_doctor.py checks they agree).
# The ceiling is the newest release with prebuilt cu128 kernels. FlashInfer 0.7 has not been measured on a GPU
#, so 0.7 or later is a WARN.
FLASHINFER_FLOOR = "0.6.13"
FLASHINFER_CEILING = "0.6.18"
FLASHINFER_UNSUPPORTED = "0.7"
# The hint when the engine's own choice cannot be asked (no tnd/flashinfer_toolchain.py, or torch's CUDA unknown).
# Otherwise the hint names the release `tnd.flashinfer_toolchain.install_release` picks for this GPU and this
# torch, the same one `python -m tnd.flashinfer_toolchain prebuilt` and tnd-setup install.
FLASHINFER_INSTALL = (f'pip install "flashinfer-python>={FLASHINFER_FLOOR},<{FLASHINFER_CEILING}" '
                      f"(FlashInfer {FLASHINFER_UNSUPPORTED} is not supported yet)")
FLASHINFER_DISTS = ("flashinfer-python", "flashinfer")
# FlashInfer's prebuilt kernels: the compiled ops (flashinfer-jit-cache, FlashInfer's own index only) and
# the trtllm-gen cubins (flashinfer-cubin, PyPI). With neither and no nvcc, every op it lacks cannot load.
FLASHINFER_PREBUILT_DISTS = ("flashinfer-jit-cache", "flashinfer-cubin")
SHM_FLOOR = GIB
DISK_FAIL = 5 * GIB
DISK_WARN = 50 * GIB
# The variables that name where Hugging Face puts downloaded weights (the hub cache).
WEIGHT_DIR_VARS = ("HF_HUB_CACHE", "HF_HOME")
# Weights above this share of total GPU memory leave little room for the KV cache.
WEIGHTS_WARN_SHARE = 0.85


@dataclasses.dataclass
class Gpu:
    name: str
    cap: Tuple[int, int]
    memory_bytes: int


@dataclasses.dataclass
class Facts:
    """What the checks judge. Every field has a value a test can set."""

    system: str = ""
    machine: str = ""
    glibc: Optional[Tuple[int, int]] = None
    in_container: bool = False
    gpus: List[Gpu] = dataclasses.field(default_factory=list)
    driver_version: Optional[str] = None
    gpu_error: Optional[str] = None      # why NVML and nvidia-smi gave nothing
    amd_gpu: bool = False
    abi: Optional[dict] = None
    abi_path: Optional[str] = None
    python: Tuple[int, int, int] = (0, 0, 0)
    packages: Dict[str, Optional[str]] = dataclasses.field(default_factory=dict)
    engine_error: Optional[str] = None   # None: tnd._paged_core loaded
    nvcc: Optional[str] = None
    nvcc_release: Optional[str] = None
    # startup_check's ("ok" | "warn" | "fail", its lines); None when this build has no startup_check
    kernels: Optional[Tuple[str, List[str]]] = None
    # tnd.nvrtc_toolchain's Decision.to_json() for each distinct GPU capability; None when it cannot be asked
    nvrtc: Optional[List[dict]] = None
    cc: Optional[str] = "cc"             # the C compiler Triton would use; None: none found
    python_h: bool = True                # Python.h is present for this Python
    # The compilers FlashInfer's JIT runs, as (role, command) pairs, that do not preprocess C++; empty: all do
    cxx_missing: List[Tuple[str, str]] = dataclasses.field(default_factory=list)
    shm_bytes: Optional[int] = None
    # (label, path, free bytes or None when it cannot be read)
    disks: List[Tuple[str, str, Optional[int]]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Check:
    name: str
    status: str
    detail: str
    fix: str = ""


# ------------------------------------------------------------------ helpers

def version_tuple(text: str) -> Tuple[int, ...]:
    """`2.8.0+cu128` -> (2, 8, 0); `0.6.13.post1` -> (0, 6, 13)."""
    out = []
    for part in str(text).split("+")[0].split("."):
        m = re.match(r"\d+", part)
        if not m:
            break
        out.append(int(m.group()))
    return tuple(out)


def release(text: str) -> str:
    return str(text).split("+")[0].strip()


def fmt_bytes(n: Optional[int]) -> str:
    if n is None:
        return "unknown"
    return f"{n / GIB:.1f} GiB"


def driver_floor(cuda: str) -> Optional[int]:
    if cuda in DRIVER_FLOOR:
        return DRIVER_FLOOR[cuda]
    v = version_tuple(cuda)
    if len(v) >= 2:
        # A newer series than the table knows needs at least the newest floor in it.
        known = sorted((version_tuple(k), f) for k, f in DRIVER_FLOOR.items())
        if v > known[-1][0]:
            return known[-1][1]
    return None


def arch_first_cuda(cap: Tuple[int, int]) -> Optional[str]:
    """The CUDA series that first knows this GPU's architecture, or None for an older architecture.
    An unlisted minor of a listed major takes the newest series among that major's lower minors."""
    if cap in ARCH_FIRST_CUDA:
        return ARCH_FIRST_CUDA[cap]
    lower = [(version_tuple(s), s) for c, s in ARCH_FIRST_CUDA.items() if c[0] == cap[0] and c[1] <= cap[1]]
    return max(lower)[1] if lower else None


def arch_codes(cuda_archs: str) -> List[Tuple[int, str]]:
    """`80;90a;100a-real;103f` -> [(80, ''), (90, 'a'), (100, 'a'), (103, 'f')]."""
    out = []
    for item in re.split(r"[;,\s]+", cuda_archs or ""):
        m = re.match(r"(?:sm_|compute_)?(\d+)([af]?)", item)
        if m:
            out.append((int(m.group(1)), m.group(2)))
    return out


def arch_covers(code: int, suffix: str, cap: Tuple[int, int]) -> bool:
    """Whether a kernel image built for `code` (e.g. 100) with `suffix` ('', 'a', 'f') runs on `cap`.

    The rule scripts/deb/tnd-abi-activate:arch_covers applies when it picks the DEB's variant, and
    tests/test_doctor.py checks the two agree. `a` is exact. `f` covers the same major with a minor
    up to the card's. A plain image covers the same major with a minor up to the card's where a card
    proved it (major 10 and below: two B300 runs, 10.3, ran an "80;89;90;100" library), and is
    exact for major 11 and above (unmeasured).
    """
    major, minor = code // 10, code % 10
    if suffix == "a":
        return (major, minor) == cap
    if suffix == "f":
        return major == cap[0] and minor <= cap[1]
    if (major, minor) == cap:
        return True
    return major <= 10 and major == cap[0] and minor <= cap[1]


def build_covers(cuda_archs: str, cap: Tuple[int, int]) -> Optional[bool]:
    """Whether a build's architecture list has code for `cap`; None when the list is empty."""
    codes = arch_codes(cuda_archs)
    if not codes:
        return None
    return any(arch_covers(code, suffix, cap) for code, suffix in codes)


def cap_text(cap: Tuple[int, int]) -> str:
    return f"{cap[0]}.{cap[1]}"


# ------------------------------------------------------------------ the checks

def check_platform(f: Facts) -> Check:
    name = "OS and CPU"
    if f.system == "Linux" and f.machine in ("x86_64", "AMD64"):
        return Check(name, PASS, f"Linux {f.machine}")
    if f.system == "Darwin":
        return Check(name, FAIL, f"macOS on {f.machine}: qix does not run on a Mac (it needs an NVIDIA GPU)",
                     "use a Linux x86_64 machine with an NVIDIA GPU, or a cloud GPU instance")
    if f.system == "Linux":
        return Check(name, FAIL, f"Linux on {f.machine}: qix is built for x86_64 only",
                     "use a Linux x86_64 machine; ARM (Grace, Graviton) builds are not published")
    return Check(name, FAIL, f"{f.system or 'unknown OS'} on {f.machine or 'unknown CPU'}",
                 "use Linux on x86_64 (on Windows, a WSL 2 Ubuntu with the NVIDIA driver)")


def check_glibc(f: Facts) -> Check:
    name = "glibc"
    if f.system != "Linux":
        return Check(name, FAIL, "not a Linux system", "use Linux with glibc 2.28 or newer")
    if f.glibc is None:
        return Check(name, FAIL, "no glibc found (musl, e.g. Alpine?)",
                     "use a glibc distribution: Ubuntu 20.04+, Debian 10+, RHEL/Rocky/Alma 8+")
    have = f"{f.glibc[0]}.{f.glibc[1]}"
    if f.glibc < MIN_GLIBC:
        return Check(name, FAIL, f"glibc {have} is older than 2.28",
                     "use Ubuntu 20.04+, Debian 10+ or RHEL/Rocky/Alma 8+, or the qix container image")
    return Check(name, PASS, f"glibc {have}")


def check_engine(f: Facts) -> Check:
    name = "engine modules"
    if f.engine_error is None:
        return Check(name, PASS, "tnd._paged_core loads")
    dist = f.packages.get("tnd-dist")
    if dist:
        fix = f"reinstall qix for this Python ({sys.executable}): pip install --force-reinstall {dist}"
    else:
        # No pip distribution owns `tnd`: a `cmake --install` or the DEB. A pip install over it mixes two installs.
        fix = (f"on the DEB, `apt install --reinstall {DEB_PACKAGE}`; from source, rebuild and "
               f"`cmake --install` with this Python ({sys.executable}), see build-from-source.md")
    return Check(name, FAIL, f"tnd._paged_core does not load: {f.engine_error}", fix)


def _no_gpu_check(f: Facts, name: str) -> Check:
    if f.system == "Darwin":
        return Check(name, FAIL, "Apple GPUs are not supported", "use a Linux machine with an NVIDIA GPU")
    if f.amd_gpu:
        return Check(name, FAIL, "an AMD GPU was found; qix runs on NVIDIA GPUs only",
                     "use a machine with an NVIDIA " + SUPPORTED_NAMES)
    why = f" ({f.gpu_error})" if f.gpu_error else ""
    if f.gpu_error and "mismatch" in f.gpu_error.lower():
        return Check(name, FAIL, f"the NVIDIA driver does not answer{why}",
                     "the kernel module and the driver library differ, usually after a driver upgrade: reboot")
    if f.in_container:
        return Check(name, FAIL, f"no NVIDIA GPU is visible in this container{why}",
                     "start the container with `--gpus all` (Docker with the NVIDIA Container Toolkit)")
    return Check(name, FAIL, f"no NVIDIA driver or GPU found{why}; {CPU_ONLY}",
                 "install the NVIDIA driver, then check with `nvidia-smi`")


def abi_cuda(f: Facts) -> Tuple[str, str]:
    """(runtime CUDA series, the nvcc series that compiled the kernels) of this build."""
    abi = f.abi or {}
    cuda = str(abi.get("cuda") or DEFAULT_CUDA)
    return cuda, str(abi.get("cuda_build") or cuda)


def check_driver(f: Facts) -> Check:
    name = "NVIDIA driver"
    if not f.driver_version:
        return _no_gpu_check(f, name)
    cuda, _ = abi_cuda(f)
    where = "abi.json" if f.abi else f"no abi.json found, assumed CUDA {DEFAULT_CUDA}"
    have = version_tuple(f.driver_version)
    need = driver_floor(cuda)
    if need is None:
        return Check(name, WARN, f"driver {f.driver_version}; no known floor for CUDA {cuda} ({where})",
                     "if the server fails to start, update the driver to the newest production branch")
    fix = f"install NVIDIA driver {need} or newer (e.g. `apt install nvidia-driver-{need}`), then reboot"
    # A GPU whose architecture is newer than minor-version compatibility reaches (Blackwell: CUDA 12.8).
    for g in f.gpus:
        series = arch_first_cuda(g.cap)
        arch_need = driver_floor(series) if series else None
        if arch_need and (not have or have[0] < arch_need):
            return Check(name, FAIL, f"driver {f.driver_version} is older than {arch_need}: {g.name} "
                         f"(compute capability {cap_text(g.cap)}) needs a CUDA {series} driver",
                         f"install NVIDIA driver {max(need, arch_need)} or newer "
                         f"(e.g. `apt install nvidia-driver-{max(need, arch_need)}`), then reboot")
    if not have or have[0] < need:
        compat = MINOR_COMPAT_FLOOR.get(version_tuple(cuda)[0]) if version_tuple(cuda) else None
        if have and compat and have >= compat:
            return Check(name, WARN, f"driver {f.driver_version} is older than {need}, the floor for CUDA {cuda} "
                         f"({where}); it runs CUDA {cuda} through minor-version compatibility "
                         f"({'.'.join(map(str, compat))} or newer), which is not measured with qix", fix)
        floor = ".".join(map(str, compat)) if compat else str(need)
        return Check(name, FAIL, f"driver {f.driver_version} is older than {floor}, the oldest driver that runs "
                     f"CUDA {cuda} ({where})", fix)
    # No floor from `cuda_build` (the nvcc that compiled the kernels): under CUDA minor-version
    # compatibility a 12.9-compiled cubin should load on a 12.8 driver, and no driver floor for it has
    # been measured (CMakeLists.txt, `_tnd_cuda_build`). UNMEASURED until a 570 run is recorded.
    return Check(name, PASS, f"driver {f.driver_version} (CUDA {cuda} needs {need}+; {where})")


def check_gpus(f: Facts) -> Check:
    name = "GPUs"
    if not f.gpus:
        return _no_gpu_check(f, name)
    bad, uncovered, missing, unmeasured = [], [], [], []
    archs = str((f.abi or {}).get("cuda_archs") or "")
    for i, g in enumerate(f.gpus):
        hint = GPU_CLASS_HINTS.get(g.cap)
        label = f"GPU {i} {g.name} is compute capability {cap_text(g.cap)}" + (f" ({hint} class)" if hint else "")
        # No abi.json: judge against what qix can have code for (the measured list as an arch list).
        covered = build_covers(archs, g.cap) if archs else build_covers(SUPPORTED_ARCHS, g.cap)
        if g.cap[0] < MIN_MAJOR:
            bad.append(label)
        elif covered:
            if g.cap not in SUPPORTED_CAPS:
                unmeasured.append(label)
        elif archs and build_covers(SUPPORTED_ARCHS, g.cap):
            uncovered.append(f"GPU {i} {g.name} ({cap_text(g.cap)})")
            if g.cap not in missing:
                missing.append(g.cap)
        else:
            bad.append(label)
    if bad:
        return Check(name, FAIL, "; ".join(bad) + ": qix has no kernels for it",
                     "use an NVIDIA " + SUPPORTED_NAMES)
    if uncovered:
        caps = ", ".join(cap_text(c) for c in missing)
        fix = (f"rebuild with CUDAARCHS including {caps} (e.g. {';'.join(f'{c[0]}{c[1]}' for c in missing)}), "
               "or install the published wheel")
        if missing == [(10, 3)]:
            fix += "; compute capability 10.3 needs a build made with CUDA 12.9 or newer"
        return Check(name, FAIL, f"this build has no code for {', '.join(uncovered)} (built for {archs})", fix)
    if unmeasured:
        return Check(name, WARN, "; ".join(unmeasured) + ": this build's kernels run on it "
                     f"(built for {archs or SUPPORTED_ARCHS}), but no qix run on it is recorded",
                     "it should serve; if a kernel fails, report it with the GPU name, or use an NVIDIA "
                     + SUPPORTED_NAMES)
    g0 = f.gpus[0]
    if len(f.gpus) > 1 and len({(g.name, g.cap, g.memory_bytes) for g in f.gpus}) == 1:
        return Check(name, PASS, f"{len(f.gpus)} x {g0.name} ({cap_text(g0.cap)}, {fmt_bytes(g0.memory_bytes)})")
    return Check(name, PASS, ", ".join(f"{g.name} ({cap_text(g.cap)}, {fmt_bytes(g.memory_bytes)})" for g in f.gpus))


def check_python(f: Facts) -> Check:
    name = "Python"
    have = ".".join(map(str, f.python))
    if tuple(f.python[:2]) < MIN_PYTHON:
        return Check(name, FAIL, f"Python {have} is older than 3.10",
                     "use Python 3.10 or 3.12, e.g. `uv venv --python 3.12`")
    return Check(name, PASS, f"Python {have}")


def check_torch(f: Facts) -> Check:
    name = "torch"
    have = f.packages.get("torch")
    built = release((f.abi or {}).get("torch_version") or "")
    cuda, _ = abi_cuda(f)
    index = f"https://download.pytorch.org/whl/cu{cuda.replace('.', '')}"
    want = f"torch=={built}" if built and built != "none" else "torch"
    if not have:
        return Check(name, FAIL, "torch is not installed", f"pip install {want} --index-url {index}")
    if "+cpu" in have:
        return Check(name, FAIL, f"torch {have} is a CPU-only build; {CPU_ONLY}",
                     f"pip install --force-reinstall {want} --index-url {index}")
    if not built:
        return Check(name, WARN, f"torch {have}; no abi.json, so the torch this build needs is unknown",
                     "if `import tnd.sampler` names another torch, install that one")
    if built == "none" or release(have) == built:
        return Check(name, PASS, f"torch {have}" + ("" if built == "none" else f" (the build needs {built})"))
    return Check(name, FAIL, f"torch {have} is installed, but this build was linked against torch {built} exactly",
                 f"pip install {want} --index-url {index}")


def _load_toolchain():
    """tnd/flashinfer_toolchain.py, loaded from its file and not as `tnd.flashinfer_toolchain`: importing a
    `tnd` submodule runs tnd/__init__.py (numpy, the engine). The file imports only the standard library at
    module level (the install scripts run it as `python3 -I`). None when this install has no copy."""
    here = os.path.dirname(os.path.abspath(__file__))
    paths = [os.path.join(here, "tnd", "flashinfer_toolchain.py")]
    try:
        spec = importlib.util.find_spec("tnd")   # a top-level package: found, not imported
        if spec is not None and spec.origin:
            paths.insert(0, os.path.join(os.path.dirname(spec.origin), "flashinfer_toolchain.py"))
    except (ImportError, ValueError):
        pass
    for path in paths:
        if not os.path.isfile(path):
            continue
        name = "_qix_doctor_flashinfer_toolchain"
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod   # its dataclasses look their module up in sys.modules
            spec.loader.exec_module(mod)
        except Exception:  # noqa: BLE001 -- a broken copy: fall back to the wheel's range
            sys.modules.pop(name, None)
            continue
        if hasattr(mod, "install_release"):
            return mod
    return None


_TOOLCHAIN: List[object] = []


def _toolchain():
    if not _TOOLCHAIN:
        _TOOLCHAIN.append(_load_toolchain())
    return _TOOLCHAIN[0]


def torch_cuda_variant(f: Facts) -> Optional[int]:
    """torch's CUDA as FlashInfer's index names it (128): the `+cu128` tag, else abi.json's `cuda` for a
    CUDA build (PyPI's torch carries no tag). None for a CPU or ROCm torch, or when nothing says."""
    have = f.packages.get("torch") or ""
    _, _, local = have.partition("+")
    if local.startswith("cu") and local[2:].isdigit():
        return int(local[2:])
    if local or not have:
        return None
    cuda = (f.abi or {}).get("cuda") or ""
    major, _, minor = cuda.partition(".")
    return int(major) * 10 + int(minor) if major.isdigit() and minor.isdigit() else None


def toolchain_release(f: Facts, installed: Optional[str] = None, toolchain=None) -> Optional[Tuple[str, str, int]]:
    """``(release, reason, cu)``: what the engine's toolchain installs here (`install_release`, which never picks
    0.7) for this flashinfer-python (None: absent), its GPUs and torch's CUDA ``cu``. None when the toolchain or
    torch's CUDA is unknown."""
    tc = _toolchain() if toolchain is None else toolchain
    cu = torch_cuda_variant(f)
    if not tc or cu is None:
        return None
    try:
        want, why = tc.install_release(installed, cu, [g.cap for g in f.gpus])
    except Exception:  # noqa: BLE001 -- an older toolchain: the wheel's range
        return None
    return want, why, cu


def kernels_published(f: Facts, release: Optional[str] = None, toolchain=None) -> bool:
    """False only when the toolchain says FlashInfer publishes no prebuilt kernels (flashinfer-jit-cache) for
    ``release`` (default: the installed one, else the toolchain's choice) on these GPUs under torch's CUDA:
    then `prebuilt` has nothing to install and every op compiles at first use. True when it cannot tell."""
    tc = _toolchain() if toolchain is None else toolchain
    cu = torch_cuda_variant(f)
    if not tc or cu is None:
        return True
    if release is None:
        have = next((f.packages.get(d) for d in FLASHINFER_DISTS if f.packages.get(d)), None)
        got = toolchain_release(f, have, tc)
        if got is None:
            return True
        release = got[0]
    try:
        return tc.published_jit_cache(cu, [g.cap for g in f.gpus], release) is not None
    except Exception:  # noqa: BLE001 -- an older toolchain without it: as before, point at `prebuilt`
        return True


NO_PREBUILT = ("FlashInfer publishes no prebuilt kernels for this GPU and torch's CUDA, so each op compiles "
               "at first use")


def flashinfer_install(f: Facts, toolchain=None) -> str:
    """The FlashInfer install hint for this machine: the release the engine's toolchain picks for its GPUs and
    torch's CUDA, then the prebuilt-kernel command, or, when FlashInfer publishes no prebuilt kernels for that
    release on this GPU and CUDA, that each op compiles at first use. The wheel's range when the toolchain or
    torch's CUDA is unknown."""
    tc = _toolchain() if toolchain is None else toolchain
    got = toolchain_release(f, None, tc)
    if got is None:
        return FLASHINFER_INSTALL
    want, why, cu = got
    if kernels_published(f, want, tc):
        kernels = f"then `{KERNELS_FIX}` for its prebuilt kernels"
    else:
        # `prebuilt` would print nothing to install here ( review).
        kernels = "no prebuilt kernels are published for it on this GPU and CUDA: each op compiles at first use (nvcc)"
    return (f'pip install "flashinfer-python=={want}", {kernels} '
            f"(the release qix picks for cu{cu}" + (f" on {_caps_text(f)}" if f.gpus else ", no GPU visible")
            + f": {why.split(';')[0]}; FlashInfer {FLASHINFER_UNSUPPORTED} is not supported yet)")


def _caps_text(f: Facts) -> str:
    caps = sorted({g.cap for g in f.gpus})
    return ", ".join(f"sm_{a}{b}" for a, b in caps)


def check_flashinfer(f: Facts) -> Check:
    name = "FlashInfer"
    have = next((f.packages.get(d) for d in FLASHINFER_DISTS if f.packages.get(d)), None)
    cuda_build = bool(f.abi) and (f.abi or {}).get("torch_version") != "none"
    if not have:
        status = FAIL if cuda_build else WARN
        return Check(name, status, "flashinfer-python is not installed", flashinfer_install(f))
    if version_tuple(have) < version_tuple(FLASHINFER_FLOOR):
        return Check(name, FAIL, f"flashinfer {have} is older than {FLASHINFER_FLOOR}", flashinfer_install(f))
    if version_tuple(have) >= version_tuple(FLASHINFER_UNSUPPORTED):
        return Check(name, WARN, f"flashinfer {have}: {FLASHINFER_UNSUPPORTED} or later is not supported yet",
                     flashinfer_install(f))
    jit = f.packages.get("flashinfer-jit-cache")
    got = toolchain_release(f, have)
    if got is not None and version_tuple(have.split("+")[0]) < version_tuple(got[0]):
        # Below this GPU's or this CUDA's floor (0.6.18 on Blackwell and on CUDA 13): tnd-setup and `prebuilt`
        # upgrade it, so the doctor does not pass it ( review).
        return Check(name, WARN, f"flashinfer {have} is below {got[0]}, the release qix picks for this GPU and CUDA "
                     "(tnd-setup upgrades it)", flashinfer_install(f))
    if not f.nvcc and not any(f.packages.get(d) for d in FLASHINFER_PREBUILT_DISTS):
        # Audit BLD-8 / RT-4: a driver-only host with the wheel's FlashInfer has nothing that can load an op.
        # A WARN, not a FAIL: the "FlashInfer kernels" row carries the engine's own start-up verdict.
        cmd = jit_cache_command(f, have)
        fix = (f"`{cmd}` (`{KERNELS_FIX}` prints every line), or install a CUDA toolkit with nvcc" if cmd
               else f"install a CUDA toolkit with nvcc ({NO_PREBUILT})")
        return Check(name, WARN, f"flashinfer {have}, but no prebuilt kernels ({', '.join(FLASHINFER_PREBUILT_DISTS)}) "
                     "and no nvcc: FlashInfer cannot load an attention kernel it would have to compile", fix)
    return Check(name, PASS, f"flashinfer {have}" + (f", prebuilt kernels {jit}" if jit else ""))


# FlashInfer's index of flashinfer-jit-cache wheels for one CUDA variant: tnd.flashinfer_toolchain's
# JIT_CACHE_LINKS, repeated for an install without that file (tests/test_doctor.py keeps the two equal).
JIT_CACHE_LINKS = "https://flashinfer.ai/whl/cu{variant}/flashinfer-jit-cache/"


def jit_cache_command(f: Facts, have: str, toolchain=None) -> Optional[str]:
    """The pip line that installs flashinfer-jit-cache matching flashinfer-python ``have`` (FlashInfer refuses a
    jit-cache of another version) for torch's CUDA. None when torch's CUDA is unknown or the toolchain says no
    jit-cache is published for this release, GPU and CUDA."""
    tc = _toolchain() if toolchain is None else toolchain
    cu = torch_cuda_variant(f)
    if cu is None:
        return None
    variant: Optional[int] = cu
    links = JIT_CACHE_LINKS
    if tc:
        try:
            variant = tc.published_jit_cache(cu, [g.cap for g in f.gpus], release(have))
        except Exception:  # noqa: BLE001 -- an older toolchain without it: torch's own variant
            variant = cu
        links = getattr(tc, "JIT_CACHE_LINKS", links)
    if variant is None:
        return None
    return (f'pip install "flashinfer-jit-cache=={release(have)}" --no-index '
            f"--find-links {links.format(variant=variant)}")


def check_nvcc(f: Facts) -> Check:
    name = "nvcc"
    if f.nvcc:
        return Check(name, PASS, f"{f.nvcc}" + (f" (CUDA {f.nvcc_release})" if f.nvcc_release else ""))
    cuda, _ = abi_cuda(f)
    pkg = f"cuda-toolkit-{cuda.replace('.', '-')}"
    prebuilt = " (prebuilt FlashInfer kernels are installed, so this may not matter)" \
        if f.packages.get("flashinfer-jit-cache") else ""
    fix = f"install a CUDA toolkit with nvcc (CUDA {cuda}, e.g. `apt install {pkg}`, or set CUDA_HOME to one)"
    fix += (f", or FlashInfer's prebuilt kernels (`{KERNELS_FIX}` prints the commands; see installation.md)"
            if kernels_published(f) else f" ({NO_PREBUILT})")
    return Check(name, WARN,
                 "no CUDA compiler found: FlashInfer may need it to compile an attention kernel at first start" + prebuilt,
                 fix)


KERNELS_FIX = "python -m tnd.flashinfer_toolchain prebuilt"


# tnd.flashinfer_toolchain.PREBUILT_ENV, repeated for an install without that file: `0` stops qix-serve from
# installing FlashInfer's prebuilt kernels at start.
PREBUILT_ENV = "QIX_PREBUILT_KERNELS"


def fetch_enabled(env=None) -> bool:
    """qix-serve installs FlashInfer's prebuilt kernels at start unless QIX_PREBUILT_KERNELS turns it off."""
    env = os.environ if env is None else env
    return (env.get(PREBUILT_ENV) or "").strip().lower() not in ("0", "false", "no", "off")


def fetch_will_run(f: Facts) -> bool:
    """qix-serve's start-up install (`tnd.flashinfer_toolchain.fetch_prebuilt`) can run here: it is on, torch's
    CUDA variant is known (else the server has no command to run), a jit-cache is published, and this
    environment's site-packages is writable by the user running the doctor (a `User=qix` service over a
    root-owned /opt/qix is not)."""
    import sysconfig
    return (fetch_enabled() and torch_cuda_variant(f) is not None and kernels_published(f)
            and os.access(sysconfig.get_paths()["purelib"], os.W_OK))


def check_kernels(f: Facts) -> Optional[Check]:
    """The engine's own start-up verdict on FlashInfer's kernels; None when this build cannot give one."""
    if f.kernels is None:
        return None
    level, lines = f.kernels
    text = " ".join(ln.replace("auto-config: flashinfer kernels = ", "").strip() for ln in lines
                    if "flashinfer" in ln) or "FlashInfer can load its kernels"
    text = text.split("\n")[0]
    published = kernels_published(f)
    if level == "fail" and fetch_will_run(f):
        # tnd.flashinfer_toolchain.fetch_prebuilt installs them when qix-serve starts.
        return Check("FlashInfer kernels", WARN, "qix-serve installs FlashInfer's prebuilt kernels when it starts "
                     "(a download from flashinfer.ai): " + text,
                     f"to install them now, run `{KERNELS_FIX}`; {PREBUILT_ENV}=0 makes qix-serve refuse instead")
    if level == "fail":
        return Check("FlashInfer kernels", FAIL, "the server would refuse to start: " + text,
                     f"run `{KERNELS_FIX}` for the commands that install FlashInfer's prebuilt kernels, "
                     "or install a CUDA toolkit with nvcc" if published
                     else f"install a CUDA toolkit with nvcc ({NO_PREBUILT})")
    # "warn" may come from the Triton line alone (the C toolchain row reports that); the kernel cases
    # that warn are "compiled earlier in FlashInfer's JIT cache" and TND_FLASHINFER_JIT_CHECK=warn.
    if level == "warn" and ("compiled earlier" in text or "starting anyway" in text):
        return Check("FlashInfer kernels", WARN, text, f"run `{KERNELS_FIX}`" if published
                     else f"install a CUDA toolkit with nvcc ({NO_PREBUILT})")
    return Check("FlashInfer kernels", PASS, text)


# What `qix-doctor --fix` and the DEB's `tnd-cuda-env --ensure-nvrtc` install. torch 2.8.0 pins
# nvidia-cuda-nvrtc-cu12==12.8.93 exactly, so the wheel cannot require a newer one and the install needs
# --no-deps. tnd/nvrtc_toolchain.py NVRTC_REQ_CU12 repeats this range (a test keeps the two equal).
NVRTC_DIST = "nvidia-cuda-nvrtc-cu12"
NVRTC_REQ_CU12 = NVRTC_DIST + ">=12.9,<13"
NVRTC_FIX_CU12 = (f'run `qix-doctor --fix`, or pip install "{NVRTC_REQ_CU12}" --no-deps (with uv: uv pip install ...; '
                  "--no-deps because torch pins 12.8.93), then start the server again")
NVRTC_FIX_OTHER = "install a torch whose NVRTC targets this GPU"


def check_nvrtc(f: Facts) -> Optional[Check]:
    """Whether torch's run-time compiler can target every GPU; None when the engine cannot be asked.

    A WARN, never a FAIL: only a model path that calls a run-time compiled torch op fails. Qwen2.5-7B served on
    a B300 with NVRTC 12.8 (2026-12-07); a DeepSeek-V4 start on a B300 did not (a teammate's report, 2026-12-09)."""
    if not f.nvrtc:
        return None
    name = "NVRTC"
    bad = [d for d in f.nvrtc if not d.get("usable")]
    if not bad:
        d = f.nvrtc[0]
        archs = ", ".join(str(x.get("arch")) for x in f.nvrtc)
        return Check(name, PASS, f"NVRTC {d.get('version')} ({d.get('path')}) compiles for {archs}")
    d = bad[0]
    archs = ", ".join(str(x.get("arch")) for x in bad)
    version = d.get("version")
    if not version:
        return Check(name, WARN, f"no NVRTC library could be loaded ({d.get('path') or 'none found'}): torch ops "
                     "built at run time (exp2, erfc, lgamma, prod, special.*) cannot run", NVRTC_FIX_OTHER)
    return Check(name, WARN,
                 f"NVRTC {version} ({d.get('path')}) cannot compile for {archs}: torch ops built at run time "
                 "(exp2, erfc, lgamma, prod, special.*) raise on this GPU, and a model that calls one stops",
                 NVRTC_FIX_CU12 if str(version).startswith("12.") else NVRTC_FIX_OTHER)


def check_c_toolchain(f: Facts) -> Check:
    name = "C toolchain"
    missing = [w for w, ok in (("no C compiler (CC, gcc or clang)", f.cc), ("no Python.h", f.python_h)) if not ok]
    if not missing:
        return Check(name, PASS, f"{f.cc} and Python.h")
    return Check(name, FAIL, " and ".join(missing) + ": Triton builds its kernel launcher with them, so the server "
                 "refuses to start",
                 "install g++ (it brings gcc) and the Python headers (Debian/Ubuntu: apt-get install g++ python3-dev; "
                 "Fedora/RHEL: dnf install gcc-c++ python3-devel), or use uv's own Python "
                 "(uv venv --python-preference only-managed)")


def check_cxx(f: Facts) -> Check:
    """The C++ compilers FlashInfer's JIT runs. Without them, a FlashInfer kernel that is not prebuilt fails to
    compile at warm-up and the server stops. A WARN, not a FAIL: prebuilt kernels or ones compiled earlier may
    cover every kernel the model uses, and the doctor cannot tell which kernels that is."""
    name = "C++ compiler"
    if not f.cxx_missing:
        return Check(name, PASS, "nvcc's host compiler and CXX (else c++) preprocess C++")
    found = "; ".join(f"{role} {cmd} cannot preprocess C++" for role, cmd in f.cxx_missing)
    found += " (a gcc without cc1plus, as on a host without g++, cannot)"
    failure = "\"nvcc fatal : Failed to preprocess host compiler properties\""
    if f.packages.get("flashinfer-jit-cache"):
        why = f"a FlashInfer kernel not in flashinfer-jit-cache fails to compile at first start with {failure}"
    elif fetch_will_run(f):
        why = ("flashinfer-jit-cache is not installed; qix-serve installs it when it starts, and a FlashInfer kernel "
               f"outside it then fails to compile with {failure}")
    else:
        why = ("flashinfer-jit-cache is not installed, so FlashInfer compiles its kernels at first start "
               f"and that fails with {failure}")
    return Check(name, WARN, f"{found}: {why}",
                 "install g++ (Debian/Ubuntu: apt-get install g++)")


def check_shm(f: Facts) -> Check:
    name = "/dev/shm"
    multi = len(f.gpus) > 1
    if f.shm_bytes is None:
        if multi:
            return Check(name, WARN, "/dev/shm cannot be read; more than one GPU uses it to talk between processes",
                         "in Docker, start the container with `--ipc=host` (or `--shm-size=16g`)")
        return Check(name, PASS, "not read (one GPU or none: not needed)")
    if multi and f.shm_bytes < SHM_FLOOR:
        return Check(name, WARN, f"{fmt_bytes(f.shm_bytes)} with {len(f.gpus)} GPUs; NCCL needs more than that",
                     "in Docker, start the container with `--ipc=host` (or `--shm-size=16g`); in Kubernetes, "
                     "mount an emptyDir with medium: Memory at /dev/shm")
    return Check(name, PASS, fmt_bytes(f.shm_bytes))


def check_disks(f: Facts, need: Optional[int] = None) -> List[Check]:
    """One row per file system. `need` (the weights' size) is the floor only on the row that holds the
    Hugging Face hub cache; QIX_CACHE_DIR holds qix's own caches, never the weights."""
    out = []
    for label, path, free in f.disks:
        name = f"disk ({label})"
        if free is None:
            out.append(Check(name, WARN, f"{path}: cannot read free space",
                             f"make sure {path} is writable, or point {label} at a directory that is"))
            continue
        weights = any(v in WEIGHT_DIR_VARS for v in label.split(", "))
        row_need = need if weights else None
        floor = max(DISK_FAIL, row_need or 0)
        if free < floor:
            why = f", the model needs {fmt_bytes(row_need)}" if row_need and row_need > DISK_FAIL else ""
            out.append(Check(name, FAIL, f"{fmt_bytes(free)} free under {path}{why}",
                             f"free space there, or set {label} to a larger disk"))
        elif free < DISK_WARN:
            out.append(Check(name, WARN, f"{fmt_bytes(free)} free under {path}; large models need more",
                             f"set {label} to a disk with 50 GiB or more free"))
        else:
            out.append(Check(name, PASS, f"{fmt_bytes(free)} free under {path}"))
    return out


def serve_command() -> str:
    """The serve command on this install: `qix-serve` when present, else `tnd-serve`."""
    for cmd in ("qix-serve", "tnd-serve"):
        if shutil.which(cmd):
            return cmd
    return "qix-serve"


def check_model(f: Facts, model: str, size: Optional[int], source: str) -> Check:
    name = "model"
    plan = f"see the plan with `{serve_command()} --dry-run --model {model}`"
    if size is None:
        return Check(name, WARN, f"{model}: could not estimate the weights' size ({source})", plan)
    total = sum(g.memory_bytes for g in f.gpus)
    what = f"{model}: weights {fmt_bytes(size)} ({source})"
    if not total:
        return Check(name, WARN, f"{what}; no GPU memory to compare with", plan)
    against = f"{len(f.gpus)} GPU(s) hold {fmt_bytes(total)}"
    if size > total:
        return Check(name, FAIL, f"{what} do not fit: {against}",
                     f"use more or larger GPUs, or a quantized (FP8/INT4) checkpoint; {plan}")
    if size > WEIGHTS_WARN_SHARE * total:
        return Check(name, WARN, f"{what}; {against}, leaving little room for the KV cache",
                     f"expect a short context or few concurrent requests; {plan}")
    return Check(name, PASS, f"{what}; {against}. Next: {plan}")


def run_checks(f: Facts, model: Optional[str] = None,
               model_size: Optional[Tuple[Optional[int], str]] = None, weights_cached: bool = False) -> List[Check]:
    """`weights_cached`: the Hub checkpoint's weight files are already in the hub cache, so no free space
    is needed for them."""
    checks = [
        check_platform(f), check_glibc(f), check_engine(f), check_driver(f), check_gpus(f),
        check_python(f), check_torch(f), check_flashinfer(f), check_nvcc(f),
    ]
    kernels = check_kernels(f)
    nvrtc = check_nvrtc(f)
    checks += ([kernels] if kernels else []) + ([nvrtc] if nvrtc else []) + [check_c_toolchain(f), check_cxx(f),
                                                                               check_shm(f)]
    size = model_size[0] if model_size else None
    local = bool(model) and os.path.isdir(model)
    checks += check_disks(f, None if local or weights_cached else size)
    if model:
        checks.append(check_model(f, model, *(model_size or (None, "not estimated"))))
    return checks


# ------------------------------------------------------------------ reading the machine

def _glibc() -> Optional[Tuple[int, int]]:
    try:
        text = os.confstr("CS_GNU_LIBC_VERSION") or ""   # "glibc 2.35"
    except (AttributeError, ValueError, OSError):
        text = ""
    m = re.search(r"(\d+)\.(\d+)", text)
    if not m:
        lib, ver = platform.libc_ver()
        m = re.search(r"(\d+)\.(\d+)", ver) if lib == "glibc" else None
    return (int(m.group(1)), int(m.group(2))) if m else None


def _in_container() -> bool:
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return True
    try:
        with open("/proc/1/cgroup", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return False
    return any(k in text for k in ("docker", "kubepods", "containerd", "libpod"))


def _gpus_nvml() -> Tuple[List[Gpu], Optional[str], Optional[str]]:
    """(GPUs, driver version, error) through NVML; error None on success."""
    if importlib.util.find_spec("pynvml") is None:
        return [], None, "pynvml not installed"
    try:
        import pynvml  # noqa: PLC0415 -- optional, and only here
        pynvml.nvmlInit()
    except Exception as e:  # noqa: BLE001 -- any NVML failure means "ask nvidia-smi"
        return [], None, f"NVML: {e}"
    try:
        driver = pynvml.nvmlSystemGetDriverVersion()
        driver = driver.decode() if isinstance(driver, bytes) else str(driver)
        gpus = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            name = name.decode() if isinstance(name, bytes) else str(name)
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(h)
            mem = int(pynvml.nvmlDeviceGetMemoryInfo(h).total)
            gpus.append(Gpu(name, (int(major), int(minor)), mem))
        return gpus, driver, None
    except Exception as e:  # noqa: BLE001
        return [], None, f"NVML: {e}"
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def parse_nvidia_smi(text: str) -> Tuple[List[Gpu], Optional[str]]:
    """Rows of `name, compute_cap, memory.total [MiB], driver_version`."""
    gpus, driver = [], None
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        name, cap, mem, drv = parts[0], parts[1], parts[2], parts[3]
        m = re.match(r"(\d+)\.(\d+)", cap)
        if not m:
            continue
        try:
            mib = int(float(mem))
        except ValueError:
            mib = 0
        gpus.append(Gpu(name, (int(m.group(1)), int(m.group(2))), mib << 20))
        driver = drv
    return gpus, driver


def _gpus_smi() -> Tuple[List[Gpu], Optional[str], Optional[str]]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return [], None, "nvidia-smi not found"
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        return [], None, f"nvidia-smi: {e}"
    if out.returncode != 0:
        msg = (out.stdout + out.stderr).strip().splitlines()
        return [], None, "nvidia-smi: " + (msg[0] if msg else f"exit {out.returncode}")
    gpus, driver = parse_nvidia_smi(out.stdout)
    return gpus, driver, None if driver else "nvidia-smi listed no GPU"


def _amd_gpu() -> bool:
    return os.path.exists("/dev/kfd") or bool(shutil.which("rocm-smi"))


def find_abi() -> Tuple[Optional[dict], Optional[str]]:
    """The build's ABI manifest: the wheel's tnd/abi.json, else a CMake install's share/tnd/abi.json."""
    for path in (*(os.path.join(d, "abi.json") for d in _tnd_dirs()),
                 os.path.join(sys.prefix, "share", "tnd", "abi.json"),
                 "/usr/local/share/tnd/abi.json", "/usr/share/tnd/abi.json"):
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            return data, path
    return None, None


def _tnd_dirs() -> List[str]:
    """Where the `tnd` package is, found without importing it (that would run tnd/__init__.py)."""
    try:
        spec = importlib.util.find_spec("tnd")
    except Exception:  # noqa: BLE001
        return []
    return list(spec.submodule_search_locations or []) if spec else []


def _dist_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:  # noqa: BLE001 -- broken metadata reads as "not installed"
        return None


def _tnd_dist() -> Optional[str]:
    """The pip distribution that installed the `tnd` package, for the reinstall command."""
    try:
        names = importlib.metadata.packages_distributions().get("tnd") or []
    except Exception:  # noqa: BLE001
        return None
    return names[0] if names else None


def _engine_error() -> Optional[str]:
    try:
        import tnd._paged_core  # noqa: F401, PLC0415 -- the check is whether it loads
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return None


def _nvcc() -> Tuple[Optional[str], Optional[str]]:
    """The nvcc FlashInfer would run (tnd/flashinfer_toolchain.py `jit_can_build`), and its release."""
    cands = [os.environ.get("FLASHINFER_NVCC")]
    for env in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(env):
            cands.append(os.path.join(os.environ[env], "bin", "nvcc"))
    cands += [shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"]
    nvcc = next((c for c in cands if c and os.path.isfile(c) and os.access(c, os.X_OK)), None)
    if not nvcc:
        return None, None
    try:
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=30, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return nvcc, None
    m = re.search(r"release (\d+\.\d+)", out)
    return nvcc, m.group(1) if m else None


def _kernels() -> Optional[Tuple[str, List[str]]]:
    """The engine's start-up check on FlashInfer's kernels, or None when it cannot be asked.

    `startup_check` exists only in builds that refuse to start without kernels. Importing it runs
    tnd/__init__.py, so a broken engine (reported by the engine check) also gives None."""
    try:
        from tnd.flashinfer_toolchain import startup_check  # noqa: PLC0415
    except Exception:  # noqa: BLE001 -- ImportError (older build) or a broken engine: skip
        return None
    try:
        v = startup_check()
    except Exception as e:  # noqa: BLE001
        return "warn", [f"auto-config: flashinfer kernels = the check failed: {type(e).__name__}: {e}"]
    return v.level, list(v.lines)


def _nvrtc(caps: Sequence[Tuple[int, int]]) -> Optional[List[dict]]:
    """The engine's NVRTC rule for each capability, or None when it cannot be asked.

    `tnd.nvrtc_toolchain.check` is host-only: it finds the NVRTC library torch would load (the first one in
    sys.path order) and, when the library does not list the GPU's arch, compiles a one-line kernel for it.
    It does not import torch. Importing it runs tnd/__init__.py, so a broken engine gives None."""
    try:
        from tnd import nvrtc_toolchain  # noqa: PLC0415
    except Exception:  # noqa: BLE001 -- an older build or a broken engine: skip
        return None
    out: List[dict] = []
    for cap in caps:
        try:
            d = nvrtc_toolchain.check(cap, use_cache=False)
        except Exception:  # noqa: BLE001 -- a probe must never stop the doctor
            continue
        if d is not None:
            out.append(d.to_json())
    return out or None


def _c_compiler() -> Optional[str]:
    """Triton 3.4's choice (triton/runtime/build.py `_build`): CC, else gcc, else clang. Never `cc`."""
    return os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")


def _cxx_missing() -> List[Tuple[str, str]]:
    """The compilers FlashInfer 0.6.17's JIT runs that cannot preprocess C++ (`-x c++ -E -`).

    From flashinfer/jit/cpp_ext.py of 0.6.17: nvcc gets `-ccbin $CC` when CC is set; otherwise nvcc picks its own
    host compiler (NVCC_CCBIN when set, else gcc), and preprocesses C++ with it. The ninja C++ rule runs
    `$CXX`, else `c++`. A gcc without cc1plus fails: "cannot execute 'cc1plus'"."""
    host = os.environ.get("CC") or os.environ.get("NVCC_CCBIN") or "gcc"
    missing: List[Tuple[str, str]] = []
    for role, cmd in (("nvcc host compiler", host), ("CXX", os.environ.get("CXX") or "c++")):
        try:
            r = subprocess.run([*shlex.split(cmd), "-x", "c++", "-E", "-"], input="", capture_output=True,
                               text=True, timeout=30, check=False)
            ok = r.returncode == 0
        except (OSError, ValueError, subprocess.SubprocessError):
            ok = False
        if not ok:
            missing.append((role, cmd))
    return missing


def _python_h() -> bool:
    """Python.h where Triton 3.4 looks: the default scheme's include, Debian's posix_local as posix_prefix."""
    try:
        get_scheme = getattr(sysconfig, "get_default_scheme", None) or getattr(sysconfig, "_get_default_scheme")
        scheme = get_scheme()
        scheme = "posix_prefix" if scheme == "posix_local" else scheme
        return os.path.isfile(os.path.join(sysconfig.get_paths(scheme=scheme)["include"], "Python.h"))
    except (AttributeError, KeyError, OSError):
        return False


def _free_bytes(path: str) -> Optional[int]:
    p = os.path.abspath(os.path.expanduser(path))
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        st = os.statvfs(p)
    except (OSError, AttributeError):
        return None
    return st.f_bavail * st.f_frsize


def cache_dirs(env: Optional[Dict[str, str]] = None) -> List[Tuple[str, str]]:
    """(variable, directory) for where the weights go and for the qix cache, defaults filled in.

    The weights go to HF_HUB_CACHE when it is set, else HF_HOME/hub (huggingface_hub's constants).
    """
    env = os.environ if env is None else env
    xdg = env.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    if env.get("HF_HUB_CACHE"):
        hub = ("HF_HUB_CACHE", env["HF_HUB_CACHE"])
    else:
        hub = ("HF_HOME", os.path.join(env.get("HF_HOME") or os.path.join(xdg, "huggingface"), "hub"))
    return [hub, ("QIX_CACHE_DIR", env.get("QIX_CACHE_DIR") or os.path.join(xdg, "qix"))]


def gather_facts() -> Facts:
    f = Facts(system=platform.system(), machine=platform.machine(), python=tuple(sys.version_info[:3]))
    f.glibc = _glibc() if f.system == "Linux" else None
    f.in_container = f.system == "Linux" and _in_container()
    if f.system == "Linux":
        gpus, driver, err = _gpus_nvml()
        if not driver:
            gpus, driver, err2 = _gpus_smi()
            err = err2 if err2 else err
        f.gpus, f.driver_version, f.gpu_error = gpus, driver, err
        f.amd_gpu = not gpus and _amd_gpu()
    else:
        f.gpu_error = f"{f.system} has no NVIDIA driver"
    f.abi, f.abi_path = find_abi()
    for d in ("torch", *FLASHINFER_DISTS, *FLASHINFER_PREBUILT_DISTS):
        f.packages[d] = _dist_version(d)
    f.packages["tnd-dist"] = _tnd_dist()
    f.engine_error = _engine_error()
    f.nvcc, f.nvcc_release = _nvcc()
    f.kernels = None if f.engine_error else _kernels()
    f.nvrtc = None if f.engine_error or not f.gpus else _nvrtc(sorted({g.cap for g in f.gpus}))
    f.cc, f.python_h = _c_compiler(), _python_h()
    f.cxx_missing = _cxx_missing()
    f.shm_bytes = _free_or_size("/dev/shm")
    # One row per file system: two cache directories on one disk share its free space.
    by_dev: Dict[object, int] = {}
    for label, path in cache_dirs():
        dev = _device_of(path)
        if dev is not None and dev in by_dev:
            i = by_dev[dev]
            old_label, old_path, free = f.disks[i]
            f.disks[i] = (f"{old_label}, {label}", f"{old_path} and {path}", free)
            continue
        by_dev[dev if dev is not None else object()] = len(f.disks)
        f.disks.append((label, path, _free_bytes(path)))
    return f


def _free_or_size(path: str) -> Optional[int]:
    """The total size of a mounted file system such as /dev/shm."""
    try:
        st = os.statvfs(path)
    except (OSError, AttributeError):
        return None
    return st.f_blocks * st.f_frsize


def _device_of(path: str) -> Optional[int]:
    p = os.path.abspath(os.path.expanduser(path))
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        return os.stat(p).st_dev
    except OSError:
        return None


# ------------------------------------------------------------------ the model's size

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")


def local_weights_bytes(path: str) -> Tuple[Optional[int], str]:
    index = os.path.join(path, "model.safetensors.index.json")
    try:
        with open(index, encoding="utf-8") as fh:
            total = (json.load(fh).get("metadata") or {}).get("total_size")
        if total:
            return int(total), "safetensors index"
    except (OSError, ValueError, TypeError):
        pass
    sizes = [os.path.getsize(os.path.join(path, n)) for n in os.listdir(path) if n.endswith(WEIGHT_SUFFIXES)]
    if sizes:
        return sum(sizes), f"{len(sizes)} weight file(s)"
    return None, "no weight files in the directory"


def hub_weights_bytes(repo: str, fetch: Optional[Callable[[str], dict]] = None) -> Tuple[Optional[int], str]:
    """The checkpoint's size on the Hugging Face Hub: its safetensors index, else the listed file sizes.

    Downloads the index (a few kB) at most, never a weight file.
    """
    if fetch is None and importlib.util.find_spec("huggingface_hub") is None:
        return None, "huggingface_hub is not installed"
    try:
        if fetch is not None:
            return _size_from_listing(fetch(repo))
        from huggingface_hub import HfApi, hf_hub_download  # noqa: PLC0415
        try:
            index = hf_hub_download(repo, "model.safetensors.index.json")
            with open(index, encoding="utf-8") as fh:
                total = (json.load(fh).get("metadata") or {}).get("total_size")
            if total:
                return int(total), "safetensors index on the Hub"
        except Exception:  # noqa: BLE001 -- no index: one-file checkpoint, use the listing
            pass
        info = HfApi().model_info(repo, files_metadata=True)
        return _size_from_listing({"siblings": [{"rfilename": s.rfilename, "size": s.size}
                                                for s in (info.siblings or [])]})
    except Exception as e:  # noqa: BLE001
        return None, f"the Hub did not answer: {type(e).__name__}"


def hub_weights_cached(repo: str, lookup: Optional[Callable[[str, str], object]] = None) -> bool:
    """Whether every weight file of a Hub checkpoint is already in the hub cache (no download, no network).

    The files are the safetensors index's `weight_map`, else the single `model.safetensors`.
    """
    if lookup is None:
        if importlib.util.find_spec("huggingface_hub") is None:
            return False
        try:
            from huggingface_hub import try_to_load_from_cache as lookup  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            return False
    try:
        files = ["model.safetensors"]
        index = lookup(repo, "model.safetensors.index.json")
        if isinstance(index, str):
            with open(index, encoding="utf-8") as fh:
                files = sorted(set((json.load(fh).get("weight_map") or {}).values())) or files
        return all(isinstance(lookup(repo, name), str) for name in files)
    except Exception:  # noqa: BLE001 -- unreadable cache: count the weights as not there
        return False


def _size_from_listing(info: dict) -> Tuple[Optional[int], str]:
    files = [s for s in info.get("siblings") or [] if str(s.get("rfilename", "")).endswith(".safetensors")]
    if not files:
        files = [s for s in info.get("siblings") or [] if str(s.get("rfilename", "")).endswith(WEIGHT_SUFFIXES)]
    sizes = [int(s["size"]) for s in files if s.get("size")]
    if not sizes:
        return None, "the Hub lists no weight file sizes"
    return sum(sizes), f"{len(sizes)} file(s) on the Hub"


def model_weights_bytes(model: str) -> Tuple[Optional[int], str]:
    if os.path.isdir(model):
        return local_weights_bytes(model)
    return hub_weights_bytes(model)


# ------------------------------------------------------------------ output and entry point

def render(checks: Sequence[Check]) -> str:
    width = max(len(c.name) for c in checks)
    lines = ["qix doctor", ""]
    for c in checks:
        lines.append(f"  {c.status}  {c.name.ljust(width)}  {c.detail}")
        if c.fix and c.status != PASS:
            lines.append(f"        {' ' * width}  fix: {c.fix}")
    fails = sum(c.status == FAIL for c in checks)
    warns = sum(c.status == WARN for c in checks)
    lines.append("")
    if fails:
        lines.append(f"{fails} check(s) failed, {warns} warning(s). Fix the FAIL lines first.")
    else:
        lines.append(f"No failures, {warns} warning(s). This machine can serve.")
    return "\n".join(lines)


def exit_code(checks: Sequence[Check]) -> int:
    return 1 if any(c.status == FAIL for c in checks) else 0


# ------------------------------------------------------------------ --fix

def installer(python: str = sys.executable, which: Callable[[str], Optional[str]] = shutil.which,
              has_pip: Optional[bool] = None) -> Optional[List[str]]:
    """The command that installs into `python`'s environment: its own pip, else uv; None when neither exists.

    A venv made by `uv venv` has no pip module, so `python -m pip` fails there (the steps)."""
    if has_pip is None:
        has_pip = importlib.util.find_spec("pip") is not None
    if has_pip:
        return [python, "-m", "pip", "install"]
    uv = which("uv")
    return [uv, "pip", "install", "--python", python] if uv else None


def nvrtc_row_after(python: str = sys.executable, run: Callable = subprocess.run) -> Optional[str]:
    """The NVRTC row's status from a new doctor process, or None when it has no such row.

    A new process, because this one has loaded the old libnvrtc.so.12 and a library is not loaded twice from
    the same path: re-checking here would ask the old one again."""
    out = run([python, "-m", "qix_doctor", "--json"], capture_output=True, text=True, timeout=300, check=False)
    try:
        rows = json.loads(out.stdout)
    except (TypeError, ValueError):
        return None
    return next((r.get("status") for r in rows if r.get("name") == "NVRTC"), None)


def fix_nvrtc(f: Facts, python: str = sys.executable, run: Callable = subprocess.run,
              install_cmd: Optional[List[str]] = None,
              installed: Optional[Callable[[str], Optional[str]]] = None) -> Tuple[bool, str]:
    """Install an NVRTC that targets every GPU, when the NVRTC row warns on a CUDA 12 NVRTC.

    (changed, message). It installs NVRTC_REQ_CU12 with --no-deps, asks a new process for the NVRTC row, and
    puts the old release back when the row still warns. It touches nothing when the row passes or is absent."""
    row = check_nvrtc(f)
    if row is None or row.status == PASS:
        return False, "NVRTC: nothing to fix"
    if row.fix != NVRTC_FIX_CU12:
        return False, f"NVRTC: --fix cannot install this one; {row.fix}"
    cmd = install_cmd if install_cmd is not None else installer(python)
    if not cmd:
        return False, f"NVRTC: no pip and no uv for {python}; install {NVRTC_REQ_CU12} with --no-deps by hand"
    installed = installed or _dist_version
    old = installed(NVRTC_DIST)
    res = run([*cmd, "--no-deps", NVRTC_REQ_CU12], capture_output=True, text=True, timeout=600, check=False)
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "").strip().splitlines()[-1:] or ["no output"]
        return False, f"NVRTC: the install failed ({' '.join(cmd[:3])} ...): {tail[0]}"
    after = nvrtc_row_after(python, run)
    if after == PASS:
        return True, f"NVRTC: installed {NVRTC_DIST} {installed(NVRTC_DIST) or ''}".rstrip() + \
            " (was " + (old or "none") + "); start the server again"
    if old:
        run([*cmd, "--no-deps", f"{NVRTC_DIST}=={old}"], capture_output=True, text=True, timeout=600, check=False)
        return False, f"NVRTC: the new release still cannot target the GPU ({after or 'no row'}); put {old} back"
    return False, f"NVRTC: the new release still cannot target the GPU ({after or 'no row'})"


def _dist_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="qix-doctor",
        description="Check this machine for qix and name the fix for each problem. "
                    "Exit 0 when nothing failed, 1 otherwise.")
    p.add_argument("--model", default=os.environ.get("QIX_MODEL") or None,
                   help="a Hugging Face id or a local directory: compare its size with GPU memory "
                        "(default: $QIX_MODEL). Downloads no weights.")
    p.add_argument("--json", action="store_true", help="print the checks as a JSON list")
    p.add_argument("--fix", action="store_true",
                   help="install what a WARN row names when the doctor can do it safely (today: the NVRTC "
                        "row, on a pip install), then check again")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    facts = gather_facts()
    if args.fix:
        changed, message = fix_nvrtc(facts)
        print(message, file=sys.stderr if args.json else sys.stdout)
        if changed:
            # This process still holds the old library; the report comes from a new one.
            rest = [a for a in (argv if argv is not None else sys.argv[1:]) if a != "--fix"]
            return subprocess.run([sys.executable, "-m", "qix_doctor", *rest], check=False).returncode
    size = model_weights_bytes(args.model) if args.model else None
    cached = bool(args.model) and not os.path.isdir(args.model) and hub_weights_cached(args.model)
    checks = run_checks(facts, args.model, size, cached)
    if args.json:
        print(json.dumps([dataclasses.asdict(c) for c in checks], indent=2))
    else:
        print(render(checks))
    return exit_code(checks)


if __name__ == "__main__":
    sys.exit(main())
