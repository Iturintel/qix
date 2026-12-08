#!/usr/bin/env python3
"""Split a built /opt/qix bundle into the qix package and the runtime packages, each under GitHub's 2 GiB asset limit.

    deploy/packages/split-bundle.py BUILD_DIR      # run from anywhere; nfpm then runs from deploy/packages/

BUILD_DIR (deploy/packages/build) must hold the bundle build-bundle.sh wrote, moved to BUILD_DIR/qix. The script moves
the files of the large Python distributions (torch and the CUDA libraries, FlashInfer's prebuilt kernels) out of
BUILD_DIR/qix into BUILD_DIR/<package>, keeping their paths under /opt/qix, and writes one nfpm config per package:

    BUILD_DIR/qix.nfpm.yaml          nfpm.yaml with an exact dependency on each runtime package built
    BUILD_DIR/<package>.nfpm.yaml    a files-only package that installs into the same /opt/qix tree

Why: one package with everything is about 3.9 GB of already-compressed wheels (torch 889 MB, cuDNN 707 MB, cuBLAS
594 MB, NCCL 322 MB, ...), plus 1.3 GB for FlashInfer's prebuilt kernels. zstd does not shrink compressed CUDA
libraries much, so a single .deb or .rpm cannot fit in one 2 GiB release asset. The groups below are about
1.3 GB each by wheel size. docs/user/linux-packages.md ("Why several files") has the table.

Which package a file goes to is read from each distribution's RECORD. A file that two distributions list (the
namespace `nvidia/__init__.py`) goes to the first group that claims it, so no two packages own one file. A
distribution in no group stays in qix; an unknown `nvidia-*` distribution goes to qix-runtime-cu12-libs.

Settings: QIX_VERSION (required, for example 0.1.0), QIX_PRERELEASE (for example rc1), QIX_RELEASE (default 1).
Standard library only.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Package name -> distributions (normalized names), in claim order. Sizes are the manylinux x86_64 wheels that
# torch 2.8.0 pins (PyPI, 2026-12-03) and flashinfer-jit-cache 0.6.17+cu128.
GROUPS: Dict[str, Tuple[str, ...]] = {
    # torch 889, triton 156, nvrtc 88, curand 64, nvjitlink 39, cupti 10, runtime/nvtx/cufile 2: about 1.25 GB
    "qix-runtime-cu12-torch": ("torch", "triton", "nvidia-cuda-runtime-cu12", "nvidia-cuda-nvrtc-cu12",
                               "nvidia-cuda-cupti-cu12", "nvidia-curand-cu12", "nvidia-nvjitlink-cu12",
                               "nvidia-nvtx-cu12", "nvidia-cufile-cu12"),
    # cuDNN 707, cuBLAS 594: about 1.30 GB
    "qix-runtime-cu12-dnn": ("nvidia-cudnn-cu12", "nvidia-cublas-cu12"),
    # NCCL 322, cuSPARSE 288, cuSPARSELt 287, cuSOLVER 268, cuFFT 193: about 1.36 GB
    "qix-runtime-cu12-libs": ("nvidia-nccl-cu12", "nvidia-cusparse-cu12", "nvidia-cusparselt-cu12",
                              "nvidia-cusolver-cu12", "nvidia-cufft-cu12"),
    # FlashInfer's prebuilt JIT kernels: about 1.28 GB. Built only when build-bundle.sh could install them.
    "qix-flashinfer-cu12": ("flashinfer-jit-cache", "flashinfer-cubin"),
}
UNKNOWN_NVIDIA_GROUP = "qix-runtime-cu12-libs"
BASE = "qix"
PREFIX = "/opt/qix"
DEPENDS_MARKERS = {"deb": "# @runtime-depends-deb@", "rpm": "# @runtime-depends-rpm@"}


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def group_of(dist: str) -> Optional[str]:
    for pkg, dists in GROUPS.items():
        if dist in dists:
            return pkg
    if dist.startswith("nvidia-"):
        return UNKNOWN_NVIDIA_GROUP
    return None


def site_packages(bundle: Path) -> Path:
    found = sorted(bundle.glob("venv/lib/python3*/site-packages"))
    if len(found) != 1:
        raise SystemExit(f"split-bundle: expected one venv/lib/python3*/site-packages under {bundle}, found {found}")
    return found[0]


def dist_name(info: Path) -> str:
    meta = info / "METADATA"
    if meta.is_file():
        m = re.search(r"^Name:\s*(\S+)", meta.read_text(errors="replace"), re.M)
        if m:
            return normalize(m.group(1))
    return normalize(info.name.split("-")[0])


def record_paths(info: Path, site: Path, bundle: Path) -> List[Path]:
    """Every file the distribution's RECORD lists, as a path inside the bundle (others are skipped)."""
    out: List[Path] = []
    record = info / "RECORD"
    if not record.is_file():
        return out
    root = os.path.realpath(bundle)
    for line in record.read_text(errors="replace").splitlines():
        rel = line.rsplit(",", 2)[0].strip().strip('"')
        if not rel:
            continue
        p = Path(os.path.normpath(os.path.join(site, rel)))
        if os.path.commonpath([root, os.path.realpath(p.parent)]) != root:
            continue
        out.append(p)
    return out


def tree_bytes(path: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for f in files:
            total += os.lstat(os.path.join(dirpath, f)).st_size
    return total


def prune_empty_dirs(top: Path) -> None:
    for dirpath, _dirs, _files in os.walk(top, topdown=False):
        if dirpath != str(top) and not os.listdir(dirpath):
            os.rmdir(dirpath)


def split(build: Path) -> Dict[str, int]:
    """Move each grouped distribution's files from build/qix to build/<package>. Returns bytes per package."""
    bundle = build / BASE
    site = site_packages(bundle)
    claims: List[Tuple[int, str, Path]] = []
    order = {pkg: i for i, pkg in enumerate(GROUPS)}
    for info in sorted(site.glob("*.dist-info")):
        pkg = group_of(dist_name(info))
        if pkg:
            claims.append((order[pkg], pkg, info))
    moved: Dict[str, int] = {}
    for _i, pkg, info in sorted(claims, key=lambda c: (c[0], c[2].name)):
        dest_root = build / pkg
        # The RECORD's files, then whatever else is left in the .dist-info folder (RECORD may omit a file there).
        for src in record_paths(info, site, bundle) + sorted(p for p in info.rglob("*") if not p.is_dir()):
            if not os.path.lexists(src):
                continue  # already claimed by an earlier group, or never installed
            dest = dest_root / src.relative_to(bundle)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
        moved[pkg] = 0
    prune_empty_dirs(site)  # the folders the moved files leave empty: nvidia/cudnn and so on
    for pkg in list(moved):
        moved[pkg] = tree_bytes(build / pkg)
    return moved


def normalize_dir_modes(build: Path, packages: List[str]) -> int:
    """Give every directory of every package tree mode 0755. Returns how many changed.

    The packages share directories (/opt/qix/venv, .../site-packages). `uv venv` makes the venv's folders 0775, while
    split() recreates them in a runtime package with mkdir's default 0755. rpm refuses to install one directory from
    two packages when its mode differs ("file /opt/qix/venv conflicts between attempted installs"), so every .rpm
    failed on Rocky 9 (qix 0.1.3, packages); dpkg allows it. 0755: nothing under /opt/qix is meant to
    be group-writable."""
    changed = 0
    for pkg in packages:
        top = build / pkg
        for dirpath, _dirs, _files in os.walk(top):
            if os.stat(dirpath).st_mode & 0o7777 != 0o755:
                os.chmod(dirpath, 0o755)
                changed += 1
    return changed


def full_version(env: Dict[str, str]) -> str:
    """The version string apt and dnf compare: 0.1.0-1, or 0.1.0~rc1-1 for a pre-release (what nfpm writes)."""
    version = env.get("QIX_VERSION", "").strip()
    if not version:
        raise SystemExit("split-bundle: QIX_VERSION is not set (for example QIX_VERSION=0.1.0)")
    pre = env.get("QIX_PRERELEASE", "").strip()
    release = env.get("QIX_RELEASE", "").strip() or "1"
    return f"{version}~{pre}-{release}" if pre else f"{version}-{release}"


def runtime_config(pkg: str) -> str:
    return f"""# Written by split-bundle.py: the {pkg} files of the qix bundle. Pack from deploy/packages/.
name: {pkg}
arch: amd64
platform: linux
version: ${{QIX_VERSION}}
prerelease: ${{QIX_PRERELEASE}}
release: "1"
section: misc
priority: optional
maintainer: qix maintainers <https://github.com/Iturintel/qix/issues>
vendor: Iturintel
homepage: https://github.com/Iturintel/qix
license: Various (see the licence files under /opt/qix/venv)
description: |-
  Part of the qix bundle under /opt/qix: libraries the qix package depends on.
  Install it together with the qix package of the same version.
contents:
  - src: ./build/{pkg}
    dst: {PREFIX}
    type: tree
deb:
  compression: zstd
rpm:
  compression: zstd
  group: Applications/System
"""


def base_config(template: str, runtime: List[str], version: str) -> str:
    """nfpm.yaml with an exact dependency on each runtime package, put where the markers are."""
    out = template
    for fam, marker in DEPENDS_MARKERS.items():
        m = re.search(rf"^(\s*){re.escape(marker)}$", out, re.M)
        if not m:
            raise SystemExit(f"split-bundle: nfpm.yaml has no '{marker}' line")
        indent = m.group(1)
        lines = [f"{indent}- {pkg} (= {version})" if fam == "deb" else f"{indent}- {pkg} = {version}"
                 for pkg in runtime]
        out = out[:m.start()] + "\n".join(lines or [f"{indent}{marker}"]) + out[m.end():]
    return out


def main(argv: List[str]) -> int:
    if len(argv) != 1:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    build = Path(argv[0]).resolve()
    version = full_version(dict(os.environ))
    sizes = split(build)
    runtime = [pkg for pkg in GROUPS if sizes.get(pkg)]
    fixed = normalize_dir_modes(build, [BASE] + runtime)
    if fixed:
        print(f"split-bundle: {fixed} directories set to 0755, so the packages agree on every shared directory")
    for pkg in runtime:
        (build / f"{pkg}.nfpm.yaml").write_text(runtime_config(pkg))
        print(f"split-bundle: {pkg}: {sizes[pkg] / 1e6:.0f} MB unpacked")
    template = (Path(__file__).resolve().parent / "nfpm.yaml").read_text()
    (build / f"{BASE}.nfpm.yaml").write_text(base_config(template, runtime, version))
    print(f"split-bundle: {BASE}: {tree_bytes(build / BASE) / 1e6:.0f} MB unpacked; depends on "
          f"{', '.join(runtime) or 'nothing'} at {version}")
    if "qix-flashinfer-cu12" not in runtime:
        print("split-bundle: no FlashInfer prebuilt kernels in the bundle: the packages need a CUDA toolkit with nvcc")
    with open(build / BASE / "BUNDLE", "a") as fh:
        fh.write(f"PACKAGES={' '.join([BASE] + runtime)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
