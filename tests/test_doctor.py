"""qix-doctor judges a machine from facts, so each test fakes one machine and reads the verdicts.

No GPU, torch or CUDA is needed: the module is loaded from its file, and the
facts it would read from NVML, nvidia-smi and package metadata are written here.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30


def _load():
    spec = importlib.util.spec_from_file_location("qix_doctor", ROOT / "python/qix_doctor.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qix_doctor"] = mod
    spec.loader.exec_module(mod)
    return mod


doctor = _load()

ABI = {"torch_version": "2.8.0", "cuda": "12.8", "cuda_build": "12.9", "cuda_archs": "80;89;90;100;103"}


def healthy(**over):
    f = doctor.Facts(
        system="Linux", machine="x86_64", glibc=(2, 35), python=(3, 12, 3),
        gpus=[doctor.Gpu("NVIDIA B200", (10, 0), 180 * GIB)] * 2, driver_version="580.95.05",
        abi=dict(ABI), packages={"torch": "2.8.0+cu128", "flashinfer-python": "0.6.18"},
        nvcc="/usr/local/cuda/bin/nvcc", nvcc_release="12.9", shm_bytes=64 * GIB,
        disks=[("HF_HOME", "/data/hf", 900 * GIB)],
    )
    for k, v in over.items():
        setattr(f, k, v)
    return f


def by_name(checks):
    return {c.name: c for c in checks}


def test_a_healthy_b200_node_passes_every_check():
    checks = doctor.run_checks(healthy())
    assert [c.name for c in checks if c.status != doctor.PASS] == []
    assert doctor.exit_code(checks) == 0
    assert by_name(checks)["GPUs"].detail == "2 x NVIDIA B200 (10.0, 180.0 GiB)"   # identical GPUs collapse


def test_a_broken_machine_fails_each_check_with_its_fix():
    f = healthy(
        gpus=[doctor.Gpu("Tesla T4", (7, 5), 15 * GIB), doctor.Gpu("Tesla T4", (7, 5), 15 * GIB)],
        driver_version="515.65.01", packages={"torch": "2.11.0+cu130"}, nvcc=None, nvcc_release=None,
        shm_bytes=64 << 20, glibc=(2, 17), engine_error="ImportError: undefined symbol",
    )
    c = by_name(doctor.run_checks(f))
    assert c["NVIDIA driver"].status == doctor.FAIL and "570" in c["NVIDIA driver"].fix
    assert c["GPUs"].status == doctor.FAIL and "7.5" in c["GPUs"].detail and "T4" in c["GPUs"].detail
    assert c["torch"].status == doctor.FAIL and "torch==2.8.0" in c["torch"].fix
    assert c["FlashInfer"].status == doctor.FAIL          # a CUDA build without FlashInfer cannot decode
    assert c["nvcc"].status == doctor.WARN                 # a warning, never a failure
    assert c["/dev/shm"].status == doctor.WARN and "--ipc=host" in c["/dev/shm"].fix
    assert c["glibc"].status == doctor.FAIL
    assert c["engine modules"].status == doctor.FAIL
    assert "cmake --install" in c["engine modules"].fix and "pip" not in c["engine modules"].fix   # no pip dist owns tnd
    f.packages["tnd-dist"] = "iturai-qix"
    assert "pip install --force-reinstall iturai-qix" in by_name(doctor.run_checks(f))["engine modules"].fix
    assert doctor.exit_code(c.values()) == 1


def test_driver_at_the_runtime_floor_passes_whatever_compiled_the_kernels():
    """cuda_build 12.9 sets no driver floor: none is measured, and minor-version compatibility loads its cubins."""
    c = by_name(doctor.run_checks(healthy(driver_version="570.86.15")))
    assert c["NVIDIA driver"].status == doctor.PASS


def _card(name, cap, driver, gib=48):
    return by_name(doctor.run_checks(healthy(gpus=[doctor.Gpu(name, cap, gib * GIB)], driver_version=driver)))


def test_small_gpus_the_build_covers_are_not_refused():
    """Audit BLD-1 and BLD-4: a card the shipped SASS runs on is not refused, and a 12.x driver at or above the
    minor-version compatibility floor (525.60.13) WARNs below 570 instead of failing."""
    a6000 = _card("NVIDIA RTX A6000", (8, 6), "580.95.05")             # runs the sm_80 SASS; no run recorded
    assert a6000["GPUs"].status == doctor.WARN and "8.6" in a6000["GPUs"].detail
    assert "no qix run on it is recorded" in a6000["GPUs"].detail
    assert doctor.exit_code(a6000.values()) == 0
    l4 = _card("NVIDIA L4", (8, 9), "535.183.01", 22)
    assert l4["GPUs"].status == doctor.PASS
    assert l4["NVIDIA driver"].status == doctor.WARN and "minor-version compatibility" in l4["NVIDIA driver"].detail
    assert "570" in l4["NVIDIA driver"].fix and doctor.exit_code(l4.values()) == 0
    a100 = _card("NVIDIA A100-SXM4-80GB", (8, 0), "550.54.15", 80)
    assert a100["GPUs"].status == doctor.PASS and a100["NVIDIA driver"].status == doctor.WARN
    old = _card("NVIDIA A100-SXM4-80GB", (8, 0), "520.61.05", 80)     # below 525.60.13: no compatibility
    assert old["NVIDIA driver"].status == doctor.FAIL and "525.60.13" in old["NVIDIA driver"].detail


def test_rtx_50_needs_the_cuda_12_8_driver_and_old_cards_stay_refused():
    rtx = healthy(gpus=[doctor.Gpu("NVIDIA GeForce RTX 5090", (12, 0), 32 * GIB)], driver_version="560.35.03")
    rtx.abi["cuda_archs"] = "80;89;90;100;103;120"
    c = by_name(doctor.run_checks(rtx))
    assert c["NVIDIA driver"].status == doctor.FAIL and "570" in c["NVIDIA driver"].fix
    assert "RTX 5090" in c["NVIDIA driver"].detail
    rtx.driver_version = "575.57.08"
    c = by_name(doctor.run_checks(rtx))
    assert c["NVIDIA driver"].status == doctor.PASS and c["GPUs"].status == doctor.PASS
    t4 = _card("Tesla T4", (7, 5), "580.95.05", 15)
    assert t4["GPUs"].status == doctor.FAIL and "T4" in t4["GPUs"].detail and "no kernels" in t4["GPUs"].detail


def test_b300_needs_the_cuda_12_9_driver_compatibility_or_not():
    """sm_103 is new in CUDA 12.9: the arch floor is per compute capability, not per major, so a B300 on a
    570 driver fails under a cu129 build (as on develop) instead of slipping through minor-version compatibility."""
    b300 = healthy(gpus=[doctor.Gpu("NVIDIA B300", (10, 3), 270 * GIB)], driver_version="570.124.06")
    b300.abi.update(cuda="12.9", cuda_archs="80;89;90;100a;103a")
    c = by_name(doctor.run_checks(b300))["NVIDIA driver"]
    assert c.status == doctor.FAIL and "575" in c.detail and "575" in c.fix and "B300" in c.detail
    b300.driver_version = "575.57.08"
    assert by_name(doctor.run_checks(b300))["NVIDIA driver"].status == doctor.PASS
    b200 = healthy(driver_version="570.124.06")                     # sm_100 is new in 12.8: 570 still runs it
    assert by_name(doctor.run_checks(b200))["NVIDIA driver"].status == doctor.PASS
    assert doctor.arch_first_cuda((10, 3)) == "12.9" and doctor.arch_first_cuda((12, 0)) == "12.8"
    assert doctor.arch_first_cuda((10, 1)) == "12.8" and doctor.arch_first_cuda((9, 0)) is None


def test_a_cpu_only_host_is_refused_plainly():
    c = by_name(doctor.run_checks(healthy(gpus=[], driver_version=None, packages={
        "torch": "2.8.0+cpu", "flashinfer-python": "0.6.18"})))
    for row in ("NVIDIA driver", "GPUs", "torch"):
        assert c[row].status == doctor.FAIL and "CPU-only hosts are not supported" in c[row].detail, row


def test_flashinfer_without_prebuilt_kernels_or_nvcc_warns_with_the_pip_line():
    """Audit BLD-8 / RT-4: no flashinfer-jit-cache, no flashinfer-cubin and no nvcc is a WARN naming the install."""
    f = healthy(gpus=[doctor.Gpu("NVIDIA L4", (8, 9), 22 * GIB)], nvcc=None, nvcc_release=None)
    row = by_name(doctor.run_checks(f))["FlashInfer"]
    assert row.status == doctor.WARN and "no nvcc" in row.detail
    assert "pip install" in row.fix or "nvcc" in row.fix
    cmd = doctor.jit_cache_command(f, "0.6.18", toolchain=False)
    assert cmd == ('pip install "flashinfer-jit-cache==0.6.18" --no-index '
                   "--find-links https://flashinfer.ai/whl/cu128/flashinfer-jit-cache/")
    f.packages["flashinfer-jit-cache"] = "0.6.18+cu128"
    assert by_name(doctor.run_checks(f))["FlashInfer"].status == doctor.PASS
    tc_path = ROOT / "python/tnd/flashinfer_toolchain.py"
    assert f'JIT_CACHE_LINKS = "{doctor.JIT_CACHE_LINKS}"' in tc_path.read_text()


def test_machines_without_an_nvidia_gpu_are_refused_plainly():
    mac = by_name(doctor.run_checks(healthy(system="Darwin", machine="arm64", gpus=[], driver_version=None)))
    assert mac["OS and CPU"].status == doctor.FAIL and "Mac" in mac["OS and CPU"].detail
    assert "Apple" in mac["GPUs"].detail
    amd = by_name(doctor.run_checks(healthy(gpus=[], driver_version=None, amd_gpu=True)))
    assert "AMD" in amd["GPUs"].detail
    box = by_name(doctor.run_checks(healthy(gpus=[], driver_version=None, in_container=True)))
    assert "--gpus all" in box["NVIDIA driver"].fix


def test_b300_follows_the_install_time_arch_rule():
    f = healthy(gpus=[doctor.Gpu("NVIDIA B300", (10, 3), 270 * GIB)])
    for archs in ("80;89;90;100", "80;90;100f", "70;75;80;86;89;90;100"):   # plain sm_100 ran on two B300s
        f.abi["cuda_archs"] = archs
        assert by_name(doctor.run_checks(f))["GPUs"].status == doctor.PASS, archs
    f.abi["cuda_archs"] = "90a;100a"                      # an arch-specific image is exact
    c = by_name(doctor.run_checks(f))["GPUs"]
    assert c.status == doctor.FAIL and "10.3" in c.fix and "CUDA 12.9" in c.fix


def test_an_rtx_50_series_card_passes_on_a_build_with_120_and_fails_with_a_rebuild_fix_without():
    """12.0 is a supported capability. A build carrying 120 passes; a build without it fails with
    the rebuild line naming 12.0, not "qix has no kernels for it"."""
    f = healthy(gpus=[doctor.Gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition", (12, 0), 96 * GIB)])
    f.abi["cuda_archs"] = "80;89;90;100;103;120"
    assert by_name(doctor.run_checks(f))["GPUs"].status == doctor.PASS
    f.abi["cuda_archs"] = "80;89;90;100;103"
    c = by_name(doctor.run_checks(f))["GPUs"]
    assert c.status == doctor.FAIL and "no kernels" not in c.detail and "CUDAARCHS including 12.0" in c.fix
    f.gpus = [doctor.Gpu("NVIDIA GB10", (12, 1), 120 * GIB)]          # a plain sm_120 image is exact on 12.1
    f.abi["cuda_archs"] = "80;89;90;100;103;120"
    assert by_name(doctor.run_checks(f))["GPUs"].status == doctor.FAIL


def test_an_uncovered_gpu_names_its_own_capability_in_the_fix():
    f = healthy(gpus=[doctor.Gpu("NVIDIA L40S", (8, 9), 45 * GIB)])
    f.abi["cuda_archs"] = "90a;100a"
    c = by_name(doctor.run_checks(f))["GPUs"]
    assert c.status == doctor.FAIL and "CUDAARCHS including 8.9" in c.fix and "12.9" not in c.fix


def test_kernels_the_server_cannot_load_fail_and_a_missing_c_toolchain_fails():
    """The engine's start-up verdict on FlashInfer's kernels is the doctor's; no startup_check means no row."""
    assert "FlashInfer kernels" not in by_name(doctor.run_checks(healthy()))
    refuse = ["auto-config: flashinfer kernels = no prebuilt FlashInfer kernels (flashinfer-jit-cache is not "
              "installed) and no CUDA compiler (nvcc), so FlashInfer cannot load its attention kernels.\n    To start"]
    # qix-serve installs the prebuilt kernels itself at start (QIX_PREBUILT_KERNELS unset): a WARN that says so.
    c = by_name(doctor.run_checks(healthy(kernels=("fail", refuse), nvcc=None)))
    assert c["FlashInfer kernels"].status == doctor.WARN
    assert "qix-serve installs FlashInfer's prebuilt kernels" in c["FlashInfer kernels"].detail
    assert "python -m tnd.flashinfer_toolchain prebuilt" in c["FlashInfer kernels"].fix
    # QIX_PREBUILT_KERNELS=0: the server refuses, as before.
    os.environ[doctor.PREBUILT_ENV] = "0"
    try:
        c = by_name(doctor.run_checks(healthy(kernels=("fail", refuse), nvcc=None)))
    finally:
        del os.environ[doctor.PREBUILT_ENV]
    assert c["FlashInfer kernels"].status == doctor.FAIL
    assert "python -m tnd.flashinfer_toolchain prebuilt" in c["FlashInfer kernels"].fix
    assert "prebuilt kernels" in c["nvcc"].fix and c["nvcc"].status == doctor.WARN
    # The server cannot install them: a site-packages this user cannot write (a User=qix service over a
    # root-owned /opt/qix), or torch's CUDA variant unknown (no command to run). The refusal stands.
    real_access = doctor.os.access
    doctor.os.access = lambda path, mode: False
    try:
        c = by_name(doctor.run_checks(healthy(kernels=("fail", refuse), nvcc=None)))
    finally:
        doctor.os.access = real_access
    assert c["FlashInfer kernels"].status == doctor.FAIL
    f = healthy(kernels=("fail", refuse), nvcc=None)
    real_variant = doctor.torch_cuda_variant
    doctor.torch_cuda_variant = lambda facts: None
    try:
        assert by_name(doctor.run_checks(f))["FlashInfer kernels"].status == doctor.FAIL
    finally:
        doctor.torch_cuda_variant = real_variant
    triton_only = ["auto-config: triton = no C compiler", "auto-config: flashinfer kernels = prebuilt where "
                   "installed; nvcc /usr/local/cuda/bin/nvcc compiles the rest"]
    c = by_name(doctor.run_checks(healthy(kernels=("warn", triton_only), cc=None, python_h=False)))
    assert c["FlashInfer kernels"].status == doctor.PASS
    assert c["C toolchain"].status == doctor.FAIL and "Python.h" in c["C toolchain"].detail
    assert "python3-dev" in c["C toolchain"].fix and "only-managed" in c["C toolchain"].fix
    assert doctor.exit_code(c.values()) == 1


def test_a_missing_cxx_compiler_warns_and_names_the_nvcc_failure():
    """A host with gcc but no g++ passes the C toolchain row and still cannot JIT a FlashInfer kernel: nvcc
    stops with "Failed to preprocess host compiler properties". A WARN either way, never a FAIL."""
    assert by_name(doctor.run_checks(healthy()))["C++ compiler"].status == doctor.PASS
    gcc_only = [("nvcc host compiler", "gcc"), ("CXX", "c++")]
    c = by_name(doctor.run_checks(healthy(cxx_missing=gcc_only)))
    assert c["C toolchain"].status == doctor.PASS
    row = c["C++ compiler"]
    assert row.status == doctor.WARN and "Failed to preprocess host compiler properties" in row.detail
    assert "nvcc host compiler gcc cannot preprocess C++" in row.detail
    assert "flashinfer-jit-cache is not installed" in row.detail
    assert row.fix == "install g++ (Debian/Ubuntu: apt-get install g++)"
    assert doctor.exit_code(c.values()) == 0
    f = healthy(cxx_missing=gcc_only)
    f.packages["flashinfer-jit-cache"] = "0.6.17+cu128"
    row = by_name(doctor.run_checks(f))["C++ compiler"]
    assert row.status == doctor.WARN and "not in flashinfer-jit-cache" in row.detail


def _fake_compiler(path, ok):
    path.write_text("#!/bin/sh\n" + ("exit 0\n" if ok else
                    "echo \"gcc: fatal error: cannot execute 'cc1plus'\" >&2\nexit 1\n"))
    path.chmod(0o755)
    return str(path)


def test_the_cxx_reader_asks_the_compilers_flashinfer_runs(tmp_path, monkeypatch):
    """nvcc's host compiler is CC, else NVCC_CCBIN, else gcc; the ninja C++ rule runs CXX, else c++. A working
    clang++ does not help when gcc lacks cc1plus, because nvcc still runs gcc."""
    for env in ("CC", "CXX", "NVCC_CCBIN"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    _fake_compiler(tmp_path / "gcc", ok=False)
    good = _fake_compiler(tmp_path / "clang++", ok=True)
    assert doctor._cxx_missing() == [("nvcc host compiler", "gcc"), ("CXX", "c++")]
    monkeypatch.setenv("CXX", good)
    assert doctor._cxx_missing() == [("nvcc host compiler", "gcc")]
    monkeypatch.setenv("NVCC_CCBIN", good)
    assert doctor._cxx_missing() == []
    monkeypatch.setenv("CC", str(tmp_path / "gcc"))   # FlashInfer passes -ccbin $CC, which wins
    assert doctor._cxx_missing() == [("nvcc host compiler", str(tmp_path / "gcc"))]


def test_an_nvrtc_that_cannot_target_the_gpu_warns_with_the_pip_command():
    """torch 2.8.0 installs NVRTC 12.8, which does not know the B300. The doctor repeats the engine's verdict
    (tnd.nvrtc_toolchain) and prints a command a pip install has; no verdict means no row."""
    assert "NVRTC" not in by_name(doctor.run_checks(healthy()))
    lib = "/venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
    ok = {"path": lib, "version": "12.9", "arch": "sm_103", "needed": False, "usable": True}
    c = by_name(doctor.run_checks(healthy(nvrtc=[ok])))["NVRTC"]
    assert c.status == doctor.PASS and "12.9" in c.detail and "sm_103" in c.detail and not c.fix
    old = dict(ok, version="12.8", needed=True, usable=False)
    checks = doctor.run_checks(healthy(nvrtc=[dict(ok, arch="sm_100"), old]))
    c = by_name(checks)["NVRTC"]
    assert c.status == doctor.WARN and "NVRTC 12.8" in c.detail and "sm_103" in c.detail and "sm_100" not in c.detail
    assert 'pip install "nvidia-cuda-nvrtc-cu12>=12.9,<13" --no-deps' in c.fix and "tnd-cuda-env" not in c.fix
    assert "qix-doctor --fix" in c.fix
    assert doctor.exit_code(checks) == 0
    c = by_name(doctor.run_checks(healthy(nvrtc=[dict(old, version="13.0")])))["NVRTC"]
    assert c.status == doctor.WARN and "cu12" not in c.fix
    c = by_name(doctor.run_checks(healthy(nvrtc=[dict(old, version=None, path=None)])))["NVRTC"]
    assert c.status == doctor.WARN and "no NVRTC library" in c.detail



B300_OLD_NVRTC = [{"path": "/venv/nvidia/cuda_nvrtc/lib/libnvrtc.so.12", "version": "12.8", "arch": "sm_103",
                   "needed": True, "usable": False}]


class FakeRun:
    """subprocess.run for --fix: records each command; the doctor child answers with `after` as the NVRTC row."""

    def __init__(self, after="PASS", install_rc=0):
        self.calls, self.after, self.install_rc = [], after, install_rc

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        if cmd[1:3] == ["-m", "qix_doctor"]:
            rows = [{"name": "NVRTC", "status": self.after, "detail": "", "fix": ""}] if self.after else []
            return subprocess.CompletedProcess(cmd, 0, json.dumps(rows), "")
        return subprocess.CompletedProcess(cmd, self.install_rc, "", "ERROR: no matching distribution")


def test_fix_installs_a_newer_nvrtc_with_no_deps_and_checks_in_a_new_process():
    """a pip install has no tnd-cuda-env, so `qix-doctor --fix` does its NVRTC step."""
    run = FakeRun(after="PASS")
    versions = iter(["12.8.93", "12.9.86"])
    changed, msg = doctor.fix_nvrtc(healthy(nvrtc=B300_OLD_NVRTC), python="/venv/bin/python", run=run,
                                    install_cmd=["/venv/bin/python", "-m", "pip", "install"],
                                    installed=lambda name: next(versions))
    assert changed and "12.9.86" in msg and "was 12.8.93" in msg
    assert run.calls[0] == ["/venv/bin/python", "-m", "pip", "install", "--no-deps", "nvidia-cuda-nvrtc-cu12>=12.9,<13"]
    assert run.calls[1] == ["/venv/bin/python", "-m", "qix_doctor", "--json"]
    assert len(run.calls) == 2


def test_fix_puts_the_old_nvrtc_back_when_the_new_one_still_cannot_target_the_gpu():
    run = FakeRun(after="WARN")
    changed, msg = doctor.fix_nvrtc(healthy(nvrtc=B300_OLD_NVRTC), run=run, install_cmd=["pip", "install"],
                                    installed=lambda name: "12.8.93")
    assert not changed and "put 12.8.93 back" in msg
    assert run.calls[-1] == ["pip", "install", "--no-deps", "nvidia-cuda-nvrtc-cu12==12.8.93"]


def test_fix_touches_nothing_it_should_not():
    run = FakeRun()
    ok = [dict(B300_OLD_NVRTC[0], version="12.9", needed=False, usable=True)]
    for facts in (healthy(), healthy(nvrtc=ok), healthy(nvrtc=[dict(B300_OLD_NVRTC[0], version="13.0")])):
        changed, _ = doctor.fix_nvrtc(facts, run=run, install_cmd=["pip", "install"], installed=lambda n: None)
        assert not changed
    assert run.calls == []
    failing = FakeRun(install_rc=1)
    changed, msg = doctor.fix_nvrtc(healthy(nvrtc=B300_OLD_NVRTC), run=failing, install_cmd=["pip", "install"],
                                    installed=lambda n: "12.8.93")
    assert not changed and "install failed" in msg and len(failing.calls) == 1


def test_fix_uses_uv_in_a_venv_without_pip():
    """`uv venv` makes no pip module, so `python -m pip` would fail there."""
    assert doctor.installer("/v/bin/python", has_pip=True) == ["/v/bin/python", "-m", "pip", "install"]
    assert doctor.installer("/v/bin/python", which=lambda n: "/u/uv", has_pip=False) == \
        ["/u/uv", "pip", "install", "--python", "/v/bin/python"]
    assert doctor.installer("/v/bin/python", which=lambda n: None, has_pip=False) is None


def test_the_doctor_and_the_server_warning_name_the_same_nvrtc_range():
    sys.path.insert(0, str(ROOT / "python"))
    try:
        spec = importlib.util.spec_from_file_location("_nt", ROOT / "python/tnd/nvrtc_toolchain.py")
        nt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nt)
    finally:
        sys.path.pop(0)
    assert nt.NVRTC_REQ_CU12 == doctor.NVRTC_REQ_CU12


def test_the_nvrtc_reader_asks_the_engine_rule_once_per_capability(monkeypatch):
    """`_nvrtc` passes each GPU capability to tnd.nvrtc_toolchain.check and keeps its JSON; a failing probe or
    an engine without the module gives no row."""
    import types
    seen = []

    class D:
        def __init__(self, cap):
            self.cap = cap

        def to_json(self):
            return {"arch": f"sm_{self.cap[0]}{self.cap[1]}", "usable": self.cap != (10, 3), "version": "12.8",
                    "path": "/x/libnvrtc.so.12"}

    def check(cap, use_cache=True):
        seen.append((cap, use_cache))
        if cap == (9, 0):
            raise OSError("probe broke")
        return D(cap)

    pkg = types.ModuleType("tnd")
    pkg.__path__ = []
    mod = types.ModuleType("tnd.nvrtc_toolchain")
    mod.check = check
    pkg.nvrtc_toolchain = mod
    monkeypatch.setitem(sys.modules, "tnd", pkg)
    monkeypatch.setitem(sys.modules, "tnd.nvrtc_toolchain", mod)
    rows = doctor._nvrtc([(9, 0), (10, 0), (10, 3)])
    assert seen == [((9, 0), False), ((10, 0), False), ((10, 3), False)]
    assert [r["arch"] for r in rows] == ["sm_100", "sm_103"]
    assert by_name(doctor.run_checks(healthy(nvrtc=rows)))["NVRTC"].status == doctor.WARN
    monkeypatch.setitem(sys.modules, "tnd.nvrtc_toolchain", None)
    del pkg.nvrtc_toolchain
    assert doctor._nvrtc([(10, 3)]) is None


def _activate_fn(name):
    """arch_covers as scripts/deb/tnd-abi-activate defines it in its embedded Python."""
    src = (ROOT / "scripts/deb/tnd-abi-activate").read_text(encoding="utf-8")
    m = re.search(rf"^def {name}\(.*?(?=^\S)", src, re.S | re.M)
    assert m, f"{name} not found in tnd-abi-activate"
    ns = {"re": re}
    exec(m.group(0), ns)  # noqa: S102 - trusted repo source
    return ns[name]


def test_arch_rule_matches_the_install_time_selector():
    """The doctor and tnd-abi-activate must agree on what a kernel image covers, or the doctor fails a GPU the
    installed variant was selected for (or passes one it was not)."""
    act = _activate_fn("arch_covers")
    for tok in ["80", "86", "89", "90", "90a", "100", "100a", "100f", "103", "103a", "120", "120f"]:
        for cap in [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1)]:
            assert doctor.build_covers(tok, cap) == act(tok, cap), (tok, cap)


def test_model_size_counts_only_on_the_disk_that_holds_the_weights():
    hub = (640 * GIB, "safetensors index on the Hub")
    two = [("HF_HOME", "/data/hf/hub", 2000 * GIB), ("QIX_CACHE_DIR", "/home/u/.cache/qix", 100 * GIB)]
    c = by_name(doctor.run_checks(healthy(disks=two), "org/big", hub))
    assert c["disk (HF_HOME)"].status == doctor.PASS and c["disk (QIX_CACHE_DIR)"].status == doctor.PASS
    small = [("HF_HUB_CACHE", "/data/hub", 300 * GIB), ("QIX_CACHE_DIR", "/home/u/.cache/qix", 100 * GIB)]
    c = by_name(doctor.run_checks(healthy(disks=small), "org/big", hub))
    assert c["disk (HF_HUB_CACHE)"].status == doctor.FAIL and "640.0 GiB" in c["disk (HF_HUB_CACHE)"].detail
    assert c["disk (QIX_CACHE_DIR)"].status == doctor.PASS
    c = by_name(doctor.run_checks(healthy(disks=small), "org/big", hub, weights_cached=True))
    assert c["disk (HF_HUB_CACHE)"].status == doctor.PASS        # already downloaded: no space needed
    shared = [("HF_HOME, QIX_CACHE_DIR", "/a and /b", 300 * GIB)]
    assert by_name(doctor.run_checks(healthy(disks=shared), "org/big", hub))["disk (HF_HOME, QIX_CACHE_DIR)"].status \
        == doctor.FAIL


def test_hub_cache_rows_and_cached_weights(tmp_path):
    assert doctor.cache_dirs({"HF_HOME": "/h", "XDG_CACHE_HOME": "/x"}) == [("HF_HOME", "/h/hub"), ("QIX_CACHE_DIR", "/x/qix")]
    assert doctor.cache_dirs({"HF_HOME": "/h", "HF_HUB_CACHE": "/w", "QIX_CACHE_DIR": "/q"}) == [
        ("HF_HUB_CACHE", "/w"), ("QIX_CACHE_DIR", "/q")]
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors"}}))
    have = {"model.safetensors.index.json": str(index), "m-1.safetensors": "/c/m-1"}

    def lookup(repo, name):                                       # try_to_load_from_cache's shape
        return have.get(name)

    assert doctor.hub_weights_cached("org/m", lookup) is False
    have["m-2.safetensors"] = "/c/m-2"
    assert doctor.hub_weights_cached("org/m", lookup) is True


def test_model_size_from_a_local_index_against_gpu_memory(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 400 * GIB}}))
    size = doctor.local_weights_bytes(str(tmp_path))
    assert size == (400 * GIB, "safetensors index")
    c = by_name(doctor.run_checks(healthy(), str(tmp_path), size))   # 2 x 180 GiB < 400 GiB
    assert c["model"].status == doctor.FAIL and "--dry-run" in c["model"].fix
    hub = doctor.hub_weights_bytes("org/m", fetch=lambda repo: {"siblings": [
        {"rfilename": "a.safetensors", "size": 10 * GIB}, {"rfilename": "README.md", "size": 5}]})
    assert hub[0] == 10 * GIB
    c = by_name(doctor.run_checks(healthy(), "org/m", hub))
    assert c["model"].status == doctor.PASS


def test_the_installed_entry_runs_with_numpy_torch_and_triton_unimportable():
    """The doctor must work on a broken machine. This imports the module the console script and the CMake wrapper
    run (`qix_doctor:main`, `-m qix_doctor`), so it fails if the doctor imports `tnd` (tnd/__init__.py loads numpy,
    the engine and the Triton probe) anywhere but the engine check."""
    code = (
        "import sys\n"
        "for m in ('numpy', 'torch', 'triton', 'flashinfer'): sys.modules[m] = None\n"
        f"sys.path.insert(0, {str(ROOT / 'python')!r})\n"
        "import qix_doctor\n"
        "rc = qix_doctor.main(['--json'])\n"
        "assert sys.modules['torch'] is None and sys.modules['numpy'] is None\n"
        "sys.exit(rc)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode in (0, 1), out.stderr
    rows = json.loads(out.stdout)
    assert {r["status"] for r in rows} <= {"PASS", "WARN", "FAIL"}
    assert all(set(r) == {"name", "status", "detail", "fix"} for r in rows)


def test_every_install_path_gives_the_command():
    """pip (console script), CMake install (shell wrapper) and the sdist all carry qix-doctor."""
    text = (ROOT / "pyproject.toml").read_text()
    assert 'qix-doctor = "qix_doctor:main"' in text.split("[project.scripts]", 1)[1]
    assert 'ENGINE_MODULES = ("qix_doctor",)' in (ROOT / "setup.py").read_text()
    assert "python/qix_doctor.py DESTINATION ${PYTHON_SITE_PACKAGES}" in (ROOT / "CMakeLists.txt").read_text()
    assert "include scripts/qix-doctor.in" in (ROOT / "MANIFEST.in").read_text()
    assert "scripts/qix-doctor.in" in (ROOT / "CMakeLists.txt").read_text()
    assert "-m qix_doctor" in (ROOT / "scripts/qix-doctor.in").read_text()


def test_flashinfer_range_is_the_wheels_and_0_7_is_a_warning():
    """The judged range is the wheel's own (setup.py CUDA_DEPENDENCIES); an installed 0.7 is a WARN
    (no GPU run has measured it). The DEB's 0.6.18 passes. The hint is the toolchain's
    choice for this machine, the same for a missing, an old and a 0.7 FlashInfer."""
    import re
    from pathlib import Path

    setup = (Path(__file__).resolve().parents[1] / "setup.py").read_text()
    wheel = re.search(r'CUDA_DEPENDENCIES = \("flashinfer-python>=([\d.]+),<([\d.]+)",\)', setup)
    assert wheel and (doctor.FLASHINFER_FLOOR, doctor.FLASHINFER_CEILING) == wheel.groups()
    missing = by_name(doctor.run_checks(healthy(packages={"torch": "2.8.0+cu128"})))["FlashInfer"]
    assert missing.status == doctor.FAIL
    assert "0.7 is not supported yet" in missing.fix
    old = by_name(doctor.run_checks(healthy(packages={"torch": "2.8.0+cu128", "flashinfer-python": "0.6.8"})))
    assert old["FlashInfer"].status == doctor.FAIL and old["FlashInfer"].fix == missing.fix
    new = by_name(doctor.run_checks(healthy(packages={"torch": "2.8.0+cu128", "flashinfer-python": "0.7.6"})))
    assert new["FlashInfer"].status == doctor.WARN and "not supported yet" in new["FlashInfer"].detail
    assert new["FlashInfer"].fix == missing.fix
    deb = by_name(doctor.run_checks(healthy(packages={"torch": "2.8.0+cu128", "flashinfer-python": "0.6.18"})))
    assert deb["FlashInfer"].status == doctor.PASS


def _fi_hint(caps, torch, installed=None):
    pkgs = {"torch": torch}
    if installed:
        pkgs["flashinfer-python"] = installed
    gpus = [doctor.Gpu("GPU", c, 80 * GIB) for c in caps]
    return by_name(doctor.run_checks(healthy(gpus=gpus, packages=pkgs)))["FlashInfer"]


def _pin(fix):
    m = re.search(r'flashinfer-python==([\d.]+)', fix)
    return m.group(1) if m else None


@pytest.mark.parametrize("caps, torch", [
    ([(10, 3)], "2.8.0+cu128"),      # B300 under a CUDA-12.8 torch: needs 0.6.18 and the cu129 cache
    ([(10, 0)], "2.8.0+cu128"),      # B200
    ([(9, 0)], "2.11.0+cu130"),      # any GPU under a CUDA-13 torch
    ([(10, 3)], "2.11.0+cu130"),
])
def test_the_hint_names_0_6_18_where_the_toolchain_needs_it(caps, torch):
    """the hint said `>=0.6.13,<0.6.18` on every machine, a range that excludes the release
    the engine picks on Blackwell and on CUDA 13 (`_FLOORS`), and that has no jit-cache for cu130 under 0.6.18."""
    for installed in (None, "0.6.8", "0.7.6"):
        fix = _fi_hint(caps, torch, installed).fix
        assert _pin(fix) == "0.6.18", fix
        assert "<0.6.18" not in fix
        assert "python -m tnd.flashinfer_toolchain prebuilt" in fix
        assert "0.7 is not supported yet" in fix


def test_the_hint_is_the_toolchains_own_choice():
    """The doctor asks `install_release`, the function `prebuilt_commands` asks, so the two cannot disagree."""
    tc = doctor._toolchain()
    assert tc is not None and hasattr(tc, "install_release")
    for caps, torch, cu in (([(9, 0)], "2.8.0+cu128", 128), ([(8, 0)], "2.8.0+cu128", 128),
                            ([(10, 3)], "2.8.0+cu128", 128), ([(9, 0)], "2.11.0+cu130", 130), ([], "2.8.0+cu128", 128)):
        want, _ = tc.install_release(None, cu, caps)
        assert _pin(_fi_hint(caps, torch).fix) == want
        cmd = tc.prebuilt_commands("py", None, cu, caps, installer=([], "pip install"))
        assert f'"flashinfer-python=={want}"' in cmd[0]
        assert not want.startswith("0.7")


def test_a_hopper_on_cuda_12_is_pointed_at_a_release_inside_the_wheels_range():
    fix = _fi_hint([(9, 0)], "2.8.0+cu128").fix
    assert _pin(fix) == "0.6.13"


def test_pypi_torch_with_no_tag_takes_abi_cuda_and_a_cpu_torch_falls_back_to_the_range():
    assert doctor.torch_cuda_variant(healthy(packages={"torch": "2.8.0"})) == 128
    assert doctor.torch_cuda_variant(healthy(packages={"torch": "2.8.0+cpu"})) is None
    fix = _fi_hint([(9, 0)], "2.8.0+cpu").fix
    assert fix == doctor.FLASHINFER_INSTALL


def test_without_a_toolchain_the_hint_is_the_wheels_range():
    f = healthy(packages={"torch": "2.8.0+cu128"})
    assert doctor.flashinfer_install(f, toolchain=False) == doctor.FLASHINFER_INSTALL


@pytest.mark.parametrize("caps, torch, installed", [
    ([(10, 3)], "2.8.0+cu128", "0.6.17"),    # B300 with the wheel's default
    ([(10, 0)], "2.8.0+cu128", "0.6.13"),    # B200 at the floor of the wheel's range
    ([(10, 3)], "2.8.0+cu128", "0.6.15"),
    ([(9, 0)], "2.11.0+cu130", "0.6.17"),    # CUDA 13 needs 0.6.18 on any GPU
])
def test_a_release_below_the_gpus_floor_warns_with_the_toolchains_choice(caps, torch, installed):
    """ review: 0.6.13 to 0.6.17 passed on Blackwell although tnd-setup upgrades it to 0.6.18."""
    c = _fi_hint(caps, torch, installed)
    assert c.status == doctor.WARN, c
    assert "below 0.6.18" in c.detail and _pin(c.fix) == "0.6.18"


@pytest.mark.parametrize("caps, torch, installed", [
    ([(9, 0)], "2.8.0+cu128", "0.6.17"),     # Hopper: 0.6.17 is kept, not moved to 0.6.13
    ([(9, 0)], "2.8.0+cu128", "0.6.13"),
    ([(10, 3)], "2.8.0+cu128", "0.6.18"),    # the DEB's release on a B300
    ([(9, 0)], "2.11.0+cu130", "0.6.18"),
])
def test_a_release_at_or_above_the_floor_passes(caps, torch, installed):
    assert _fi_hint(caps, torch, installed).status == doctor.PASS


def test_without_a_published_jit_cache_the_hint_says_ops_compile_at_first_use():
    """ review: `prebuilt` installs nothing where FlashInfer publishes no jit-cache for the GPU and CUDA
    (a cu118 torch here), so the doctor does not send the user there."""
    tc = doctor._toolchain()
    assert tc.published_jit_cache(118, [(9, 0)], "0.6.13") is None
    fix = _fi_hint([(9, 0)], "2.4.0+cu118").fix
    assert _pin(fix) == "0.6.13"
    assert "tnd.flashinfer_toolchain prebuilt" not in fix and "compiles at first use" in fix
    refuse = ["auto-config: flashinfer kernels = no prebuilt FlashInfer kernels (flashinfer-jit-cache is not "
              "installed) and no CUDA compiler (nvcc), so FlashInfer cannot load its attention kernels."]
    f = healthy(gpus=[doctor.Gpu("H100", (9, 0), 80 * GIB)], kernels=("fail", refuse), nvcc=None,
                packages={"torch": "2.4.0+cu118", "flashinfer-python": "0.6.13"})
    c = by_name(doctor.run_checks(f))
    for row in ("FlashInfer kernels", "nvcc"):
        assert "tnd.flashinfer_toolchain prebuilt" not in c[row].fix, c[row]
        assert "compiles at first use" in c[row].fix
    # Where a jit-cache is published, `prebuilt` is still the fix.
    assert "tnd.flashinfer_toolchain prebuilt" in _fi_hint([(9, 0)], "2.8.0+cu128").fix
