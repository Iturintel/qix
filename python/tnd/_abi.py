"""The torch release a pip-installed `libtnd_paged_cuda.so` was linked against.

A CUDA wheel carries two files side by side in the package directory:
`libtnd_paged_cuda.so` (the torch.ops library the sampler and the V4 kernels
load) and `abi.json` (written by CMake at build time: the torch release and the
CUDA series of that build). The library loads only against that torch release.

With another torch, `torch.ops.load_library` fails with an undefined symbol,
`tnd/sampler.py` logs a warning, and decode runs eager. Measured on a B200,
2026-08-23 (scripts/deb/tnd-serve-launch): 324 gen tok/s instead of 1,698, with
200 of 200 requests answered and no error. `require_matching_torch` turns that
into an ImportError that names both versions and the command that fixes it.

A DEB install has no `abi.json` in the package directory (its manifest is
/usr/share/tnd/abi.json, and `tnd-abi-activate` picks the variant), so nothing
here applies to it. Neither does it apply to a host-only wheel or a build tree.
"""

from __future__ import annotations

import json
import os

MANIFEST = "abi.json"


def manifest(pkg_dir: str | None = None) -> dict | None:
    """The package-local ABI manifest, or None when this install has none."""
    path = os.path.join(pkg_dir or os.path.dirname(os.path.abspath(__file__)), MANIFEST)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def release(version: str) -> str:
    """`2.8.0+cu128` -> `2.8.0`: the part of a torch version the ABI follows."""
    return str(version).split("+")[0].strip()


def torch_mismatch(abi: dict | None, torch_version: str) -> str | None:
    """Why this torch cannot load the packaged library, or None when it can.

    None also when there is no manifest, or the manifest says the build is
    torch-free (`torch_version` "none").
    """
    if not abi:
        return None
    built = release(abi.get("torch_version") or "")
    if not built or built == "none":
        return None
    running = release(torch_version)
    if running == built:
        return None
    return (
        f"this tnd build's CUDA library was linked against torch {built} "
        f"(CUDA {abi.get('cuda') or 'unknown'}), but torch {torch_version} is installed. "
        f"The library cannot load against it, and decode would run eager, several times slower. "
        f"Fix: pip install torch=={built}"
    )


def require_matching_torch(torch_version: str, pkg_dir: str | None = None) -> None:
    """Raise ImportError when the packaged library was built for another torch."""
    why = torch_mismatch(manifest(pkg_dir), torch_version)
    if why:
        raise ImportError(why)
