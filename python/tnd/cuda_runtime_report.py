"""Log which CUDA runtime, cuBLASLt and driver this process really runs on.

The core library (``libtnd_paged_cuda.so``) is compiled by one nvcc and runs on
the CUDA runtime that torch loads. For the cu128-torch2.8 build that is nvcc
12.9 against torch's 12.8 ``libcudart.so.12`` and ``libcublasLt.so.12``. A
system cuBLAS on the default library path can put a second cuBLASLt in the
process. Before this module only ``scripts/tnd-verify-arch.sh`` (Tier 2a)
printed these versions, at install time. A benchmark log could not say which
versions served it.

What it reads, with no CUDA context and no GPU launch:

1. **Which libraries are loaded.** ``/proc/self/maps`` names every mapped
   ``libcudart.so.N`` and ``libcublasLt.so.N``. torch maps both at
   ``import torch``.
2. **Their versions.** ``cudaRuntimeGetVersion`` and ``cudaDriverGetVersion``
   from the mapped cudart, ``cublasLtGetVersion`` from the mapped cuBLASLt.
3. **The driver release.** ``/proc/driver/nvidia/version`` (e.g. 580.95.05).
4. **The toolkit that built the library.** ``cuda_build`` in the ABI
   manifest: ``tnd/abi.json`` for a wheel, ``/usr/share/tnd/abi.json`` for the
   DEB.

It logs one ``auto-config: cuda runtime = ...`` line, once per process, at
INFO. It warns, and refuses nothing, when a library is mapped twice or the
cuBLASLt is not the one inside torch's install.

``python -m tnd.cuda_runtime_report [--json]`` runs it as a script (it imports
torch first, so the libraries are mapped).
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import logging
import os
import re
import sys
from typing import Callable, Dict, List, Optional, Sequence

logger = logging.getLogger("tnd.cuda_runtime_report")

_CUDART_RE = re.compile(r"(^|/)libcudart\.so\.\d+(\.\d+)*$")
_CUBLASLT_RE = re.compile(r"(^|/)libcublasLt\.so\.\d+(\.\d+)*$")
DEB_MANIFEST = "/usr/share/tnd/abi.json"
DRIVER_VERSION_FILE = "/proc/driver/nvidia/version"


@dataclasses.dataclass(frozen=True)
class Report:
    """What this process runs on. A field is None when it could not be read."""
    cudart_paths: List[str]
    cudart_version: Optional[str]
    cublaslt_paths: List[str]
    cublaslt_version: Optional[str]
    driver_cuda: Optional[str]
    driver_release: Optional[str]
    cuda_build: Optional[str]
    warnings: List[str]
    # One version per entry of cublaslt_paths (the first equals cublaslt_version).
    cublaslt_versions: List[Optional[str]] = dataclasses.field(default_factory=list)

    def log_line(self) -> str:
        def lib(name: str, version: Optional[str], paths: List[str],
                versions: Optional[List[Optional[str]]] = None) -> str:
            if not paths:
                return f"{name} not loaded"
            if len(paths) == 1:
                return f"{name} {version or 'unknown'} ({paths[0]})"
            # Two or more copies: each path with its own version.
            vs = versions or [version] + [None] * (len(paths) - 1)
            return f"{name} " + ", ".join(f"{v or 'unknown'} ({p})" for v, p in zip(vs, paths))
        driver = self.driver_release or "unknown"
        if self.driver_cuda:
            driver += f" (CUDA {self.driver_cuda})"
        line = (f"auto-config: cuda runtime = {lib('cudart', self.cudart_version, self.cudart_paths)}, "
                f"{lib('cuBLASLt', self.cublaslt_version, self.cublaslt_paths, self.cublaslt_versions)}, driver {driver}, "
                f"built with nvcc {self.cuda_build or 'unknown'}")
        return line + "".join(f" -- {w}" for w in self.warnings)

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


# ------------------------------------------------------------------ readers

def mapped(pattern: "re.Pattern[str]", maps_text: str) -> List[str]:
    """The distinct real files in ``maps_text`` whose path matches ``pattern``, in order."""
    out: List[str] = []
    for line in maps_text.splitlines():
        parts = line.split()
        if len(parts) >= 6 and pattern.search(parts[-1]):
            path = os.path.realpath(parts[-1])
            if path not in out:
                out.append(path)
    return out


def runtime_version(code: int) -> str:
    """``cudaRuntimeGetVersion`` / ``cudaDriverGetVersion`` form: 12080 -> "12.8"."""
    return f"{code // 1000}.{(code % 1000) // 10}"


def cublaslt_version(code: int) -> str:
    """``cublasLtGetVersion`` form: 120804 -> "12.8.4"; 0 means unknown."""
    return f"{code // 10000}.{(code % 10000) // 100}.{code % 100}"


def driver_release(text: str) -> Optional[str]:
    """``/proc/driver/nvidia/version`` -> "580.95.05". Covers the open and the closed kernel module."""
    m = re.search(r"Kernel Module(?:\s+for\s+\S+)?\s+(\d+\.\d+(?:\.\d+)?)", text)
    return m.group(1) if m else None


def _read(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _manifest_cuda_build(pkg_dir: Optional[str] = None) -> Optional[str]:
    """``cuda_build`` from the wheel's tnd/abi.json, else the DEB's /usr/share/tnd/abi.json."""
    here = pkg_dir or os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "abi.json"), DEB_MANIFEST):
        text = _read(path)
        if text is None:
            continue
        try:
            data = json.loads(text)
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("cuda_build"):
            return str(data["cuda_build"])
    return None


def _cublaslt_version_of(path: str) -> Optional[str]:
    """``cublasLtGetVersion`` of one mapped cuBLASLt; None when it cannot be asked."""
    try:
        lib = ctypes.CDLL(path)
        lib.cublasLtGetVersion.restype = ctypes.c_size_t
        code = int(lib.cublasLtGetVersion())
        return cublaslt_version(code) if code else None
    except (OSError, AttributeError):
        return None


def _ctypes_versions(cudart: Optional[str], cublaslt: Optional[str]) -> Dict[str, Optional[str]]:
    """Ask the mapped libraries. A library already in the process is not loaded a second time."""
    out: Dict[str, Optional[str]] = {"cudart": None, "driver": None, "cublaslt": None}
    if cudart:
        try:
            lib = ctypes.CDLL(cudart)
            v = ctypes.c_int(0)
            if lib.cudaRuntimeGetVersion(ctypes.byref(v)) == 0 and v.value:
                out["cudart"] = runtime_version(v.value)
            v = ctypes.c_int(0)
            if lib.cudaDriverGetVersion(ctypes.byref(v)) == 0 and v.value:
                out["driver"] = runtime_version(v.value)
        except (OSError, AttributeError):
            pass
    if cublaslt:
        out["cublaslt"] = _cublaslt_version_of(cublaslt)
    return out


# ------------------------------------------------------------------ the report

def build(maps_text: str, *, torch_root: Optional[str] = None,
          versions: Callable[[Optional[str], Optional[str]], Dict[str, Optional[str]]] = _ctypes_versions,
          lt_version: Callable[[str], Optional[str]] = _cublaslt_version_of,
          driver_text: Optional[str] = None, cuda_build: Optional[str] = None) -> Report:
    """The report, with every input injected (the tests pass fakes)."""
    cudarts = mapped(_CUDART_RE, maps_text)
    cublaslts = mapped(_CUBLASLT_RE, maps_text)
    v = versions(cudarts[0] if cudarts else None, cublaslts[0] if cublaslts else None)
    warnings: List[str] = []
    for name, paths in (("libcudart", cudarts), ("libcublasLt", cublaslts)):
        if len(paths) > 1:
            warnings.append(f"two {name} copies are loaded: {', '.join(paths)}")
    if torch_root and cublaslts and not all(p.startswith(os.path.realpath(torch_root)) for p in cublaslts):
        warnings.append(f"the loaded cuBLASLt is not the one inside torch's install ({torch_root}); "
                        "a system cuBLAS on the library path can do this")
    # Every copy is already mapped, so asking it loads nothing new.
    lt_versions = ([v.get("cublaslt")] + [lt_version(p) for p in cublaslts[1:]]) if cublaslts else []
    return Report(cudart_paths=cudarts, cudart_version=v.get("cudart"),
                  cublaslt_paths=cublaslts, cublaslt_version=v.get("cublaslt"),
                  cublaslt_versions=lt_versions,
                  driver_cuda=v.get("driver"),
                  driver_release=driver_release(driver_text) if driver_text else None,
                  cuda_build=cuda_build, warnings=warnings)


def _torch_root() -> Optional[str]:
    """The site-packages directory that holds torch and its nvidia wheels, when torch is imported."""
    torch = sys.modules.get("torch")
    path = getattr(torch, "__file__", None)
    return os.path.dirname(os.path.dirname(path)) if path else None


def check(maps_path: str = "/proc/self/maps") -> Optional[Report]:
    """The report for this process, or None when no CUDA runtime is mapped (a CPU torch, or not Linux)."""
    maps_text = _read(maps_path)
    if not maps_text or not mapped(_CUDART_RE, maps_text):
        return None
    return build(maps_text, torch_root=_torch_root(), driver_text=_read(DRIVER_VERSION_FILE),
                 cuda_build=_manifest_cuda_build())


_REPORTED: Dict[str, bool] = {"done": False}


def report(log: logging.Logger = logger) -> Optional[Report]:
    """Log the one ``auto-config: cuda runtime = ...`` line, once per process. Never raises.

    The model loader calls it beside ``nvrtc_toolchain.report()``; torch is imported by then."""
    if _REPORTED["done"]:
        return None
    _REPORTED["done"] = True
    try:
        r = check()
    except Exception as e:  # noqa: BLE001 -- a report must never stop the start
        log.warning("auto-config: cuda runtime = unknown -- the check failed: %s", e)
        return None
    if r is not None:
        log.log(logging.WARNING if r.warnings else logging.INFO, "%s", r.log_line())
    return r


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tnd.cuda_runtime_report",
                                description="Print the CUDA runtime, cuBLASLt and driver this process runs on.")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    try:
        import torch  # noqa: F401,PLC0415 -- maps libcudart and libcublasLt
    except ImportError:
        print("torch is not importable here", file=sys.stderr)
        return 1
    r = check()
    if r is None:
        print("no CUDA runtime is loaded (a CPU torch, or not Linux)")
        return 0
    print(json.dumps(r.to_json(), indent=2) if args.json else r.log_line())
    return 0


if __name__ == "__main__":
    sys.exit(main())
