"""`tnd.flashinfer_toolchain.startup_check`: can FlashInfer load its kernels with the driver only?

With no nvcc, FlashInfer compiles every op that is not in flashinfer-jit-cache and fails inside a
ninja/nvcc call. The start-up check refuses that start before FlashInfer loads, and the JIT guard
makes a single op outside the prebuilt set fail by name. A model that never loads FlashInfer is not
checked. Everything here is mocked: no GPU and no FlashInfer; the two tests of where the check runs
import CPU torch.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from tnd import flashinfer_toolchain as ft  # noqa: E402


def _machine(monkeypatch, *, nvcc=None, jit_cache=None, flashinfer="0.6.13", compiled=(),
             cu=128, caps=((9, 0),), triton=False):
    """Mock what `startup_check` reads from the machine."""
    real_find_spec = ft.importlib.util.find_spec

    def find_spec(name, *a, **k):
        if name == "flashinfer":
            return object() if flashinfer else None
        if name == "triton":
            return object() if triton else None
        return real_find_spec(name, *a, **k)

    versions = {"flashinfer-jit-cache": jit_cache, "flashinfer-python": flashinfer}
    monkeypatch.setattr(ft.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(ft, "nvcc_path", lambda: nvcc)
    monkeypatch.setattr(ft, "_dist_version", lambda d: versions.get(d))
    monkeypatch.setattr(ft, "jit_dir_modules", lambda: list(compiled))
    monkeypatch.setattr(ft, "torch_cuda_variant", lambda: cu)
    monkeypatch.setattr(ft, "gpu_caps", lambda: list(caps))


def test_no_nvcc_and_no_prebuilt_kernels_refuses_with_the_install_commands(monkeypatch):
    _machine(monkeypatch)
    v = ft.startup_check(env={})
    assert v.level == "fail"
    text = "\n".join(v.lines)
    assert "nvcc" in text and "flashinfer-jit-cache is not installed" in text
    assert '"flashinfer-jit-cache==0.6.13" --no-index' in text
    assert "https://flashinfer.ai/whl/cu128/flashinfer-jit-cache/" in text
    assert '"flashinfer-cubin==0.6.13"' in text
    assert ft.JIT_CHECK_ENV in text

    warned = ft.startup_check(env={ft.JIT_CHECK_ENV: "warn"})
    assert warned.level == "warn"


@pytest.mark.parametrize("kw", [
    {"nvcc": "/usr/local/cuda/bin/nvcc"},
    {"jit_cache": "0.6.13+cu128"},
    {"flashinfer": None},
])
def test_nvcc_or_a_jit_cache_or_no_flashinfer_starts(monkeypatch, kw):
    _machine(monkeypatch, **kw)
    assert ft.startup_check(env={}).level == "ok"


def test_kernels_compiled_earlier_start_with_a_warning(monkeypatch):
    _machine(monkeypatch, compiled=["sampling", "norm"])
    v = ft.startup_check(env={})
    assert v.level == "warn" and "2 compiled earlier" in v.lines[0]


def test_triton_without_a_c_compiler_warns(monkeypatch):
    _machine(monkeypatch, nvcc="/usr/local/cuda/bin/nvcc", triton=True)
    monkeypatch.setattr(ft.shutil, "which", lambda name: None)
    v = ft.startup_check(env={})
    assert v.level == "warn" and any("no C compiler" in ln for ln in v.lines)


def test_a_b300_on_cu128_with_an_unmeasured_flashinfer_gets_the_cu129_cache():
    cmds = ft.prebuilt_commands("python3", "0.7.6", 128, [(10, 3)])
    assert '"flashinfer-python==0.6.18" "flashinfer-cubin==0.6.13"' in cmds[0]
    assert "/whl/cu129/" in cmds[1] and '"flashinfer-jit-cache==0.6.18"' in cmds[1]
    assert cmds[2] == "export FLASHINFER_DISABLE_VERSION_CHECK=1"
    assert ft.prebuilt_commands("python3", "0.6.13", None, []) == []


def test_pip_or_uv_whichever_the_venv_has():
    assert ft.pip_install("/v/bin/python", has_pip=True) == ([], "/v/bin/python -m pip install")
    # `uv venv` makes a venv with no pip: `python -m pip` fails there.
    assert ft.pip_install("/v/bin/python", has_pip=False, uv="/usr/bin/uv") == (
        [], "uv pip install --python /v/bin/python")
    assert ft.pip_install("/v/bin/python", has_pip=False, uv="") == (
        ["/v/bin/python -m ensurepip --upgrade"], "/v/bin/python -m pip install")
    cmds = ft.prebuilt_commands("/v/bin/python", "0.6.13", 128, [(9, 0)],
                                installer=ft.pip_install("/v/bin/python", has_pip=False, uv="uv"))
    assert cmds[0].startswith('uv pip install --python /v/bin/python "flashinfer-python==0.6.13"')
    assert cmds[1].startswith('uv pip install --python /v/bin/python "flashinfer-jit-cache==0.6.13"')


def test_only_ops_compiled_by_the_installed_flashinfer_count(monkeypatch, tmp_path):
    cache = tmp_path / ".cache" / "flashinfer"
    for rel in ("0.6.13/90a/cached_ops/norm/norm.so", "0.6.13/cached_ops/rope/rope.so",
                "0.6.10/90a/cached_ops/sampling/sampling.so"):
        (cache / rel).parent.mkdir(parents=True)
        (cache / rel).write_bytes(b"")
    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path))
    monkeypatch.setattr(ft, "_dist_version", lambda d: "0.6.13" if d == "flashinfer-python" else None)
    assert ft.jit_dir_modules() == ["norm", "rope"]
    # Unset, the check looks where tnd.serve.main points FlashInfer: <QIX_CACHE_DIR>/flashinfer.
    monkeypatch.delenv("FLASHINFER_WORKSPACE_BASE")
    monkeypatch.setenv("QIX_CACHE_DIR", str(tmp_path / "qix"))
    assert ft.flashinfer_workspace_base() == str(tmp_path / "qix" / "flashinfer")
    assert ft.jit_dir_modules() == []
    mla = tmp_path / "qix" / "flashinfer" / ".cache" / "flashinfer" / "0.6.13" / "cached_ops" / "mla" / "mla.so"
    mla.parent.mkdir(parents=True)
    mla.write_bytes(b"")
    assert ft.jit_dir_modules() == ["mla"]
    monkeypatch.setattr(ft, "_dist_version", lambda d: None)
    assert ft.jit_dir_modules() == []


def test_the_jit_guard_names_a_kernel_it_cannot_build(monkeypatch, tmp_path):
    built = []

    def get_cuda_path():
        # flashinfer/jit/cpp_ext.py, v0.6.13: raises with no toolkit.
        raise RuntimeError("Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist")

    class JitSpec:
        """Shaped like flashinfer.jit.core.JitSpec (v0.6.13): `build` always writes the
        ninja file first, and that asks for the CUDA path, even when the .so is current."""
        def __init__(self, name):
            self.name = name
            self.jit_library_path = tmp_path / name / f"{name}.so"

        def write_ninja(self):
            get_cuda_path()

        def build(self, verbose, need_lock=True):
            self.write_ninja()
            built.append(self.name)

        def build_and_load(self):
            self.build(False, need_lock=False)
            return f"loaded {self.jit_library_path.name}"

    core = types.ModuleType("flashinfer.jit.core")
    core.JitSpec = JitSpec
    jit = types.ModuleType("flashinfer.jit")
    jit.core = core
    monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.jit", jit)
    monkeypatch.setitem(sys.modules, "flashinfer.jit.core", core)
    monkeypatch.setattr(ft, "_GUARD_INSTALLED", False)
    monkeypatch.setattr(ft, "nvcc_path", lambda: None)
    monkeypatch.setattr(ft, "_dist_version", lambda d: None)

    assert ft.install_jit_guard(["pip install x"])
    with pytest.raises(ft.KernelUnavailable, match="'batch_decode_hd96'.*no CUDA compiler"):
        JitSpec("batch_decode_hd96").build(False, need_lock=False)
    assert built == []

    # Compiled earlier on this machine: the guard skips FlashInfer's build (its ninja
    # step needs nvcc) and build_and_load loads the .so.
    (tmp_path / "norm").mkdir()
    (tmp_path / "norm" / "norm.so").write_bytes(b"")
    assert JitSpec("norm").build_and_load() == "loaded norm.so"
    assert built == []

    # With an nvcc, FlashInfer's own build runs.
    monkeypatch.setattr(ft, "nvcc_path", lambda: "/usr/local/cuda/bin/nvcc")
    with pytest.raises(RuntimeError, match="Could not find nvcc"):
        JitSpec("norm").build(False)


def test_require_kernels_raises_before_the_model_loads(monkeypatch):
    _machine(monkeypatch)
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(ft, "_CHECKED", False)
    monkeypatch.delenv(ft.JIT_CHECK_ENV, raising=False)
    with pytest.raises(ft.KernelUnavailable, match="no prebuilt FlashInfer kernels"):
        ft.require_kernels()


def test_the_hint_keeps_the_wheels_flashinfer_where_it_meets_the_gpus_floor():
    # 0.6.17 is what the wheel installs (`flashinfer-python<0.6.18`). Its jit-cache is
    # published, so on a Hopper the hint keeps it: no downgrade to 0.6.13. A B300's floor
    # is 0.6.18 (`_FLOORS`), so there the hint upgrades it, as tnd-setup's `release` does
    # ( review;, amendment 2026-12-07: outside the wheel's pin).
    # The B300 takes the cu129 build, which has sm_103.
    cmds = ft.prebuilt_commands("python3", "0.6.17", 128, [(9, 0)])
    assert '"flashinfer-python==0.6.17"' in cmds[0]
    assert "/whl/cu128/" in cmds[1] and '"flashinfer-jit-cache==0.6.17"' in cmds[1]
    cmds = ft.prebuilt_commands("python3", "0.6.17", 128, [(10, 3)])
    assert '"flashinfer-python==0.6.18"' in cmds[0]
    assert "/whl/cu129/" in cmds[1] and '"flashinfer-jit-cache==0.6.18"' in cmds[1]


def test_the_hint_pairs_a_cubin_only_when_flashinfer_will_import_it():
    # no flashinfer-cubin 0.6.17 exists, and 0.6.17 with cubin 0.6.13 is not a
    # pairing the server unlocks, so `import flashinfer` refused it without the user's own
    # export. The hint leaves the cubin (and the export) out.
    cmds = ft.prebuilt_commands("python3", "0.6.17", 128, [(9, 0)])
    assert "flashinfer-cubin" not in " ".join(cmds)
    assert not any("FLASHINFER_DISABLE_VERSION_CHECK" in c for c in cmds)
    assert len(cmds) == 2
    # A matching release keeps its cubin; 0.6.18 with 0.6.13 is the known pairing.
    assert '"flashinfer-cubin==0.6.13"' in ft.prebuilt_commands("python3", "0.6.13", 128, [(9, 0)])[0]
    cmds = ft.prebuilt_commands("python3", "0.6.18", 128, [(10, 3)])
    assert '"flashinfer-cubin==0.6.13"' in cmds[0] and cmds[-1] == "export FLASHINFER_DISABLE_VERSION_CHECK=1"


class _Refused(Exception):
    pass


def _refuse(*_a, **_k):
    raise _Refused("require_kernels ran")


def test_only_a_model_that_loads_flashinfer_runs_the_check(monkeypatch):
    """A machine with no nvcc and no prebuilt kernels still serves a model that never loads
    FlashInfer (paged_attention_v1), as before the check existed."""
    pytest.importorskip("torch")
    from tnd import models
    monkeypatch.setattr(ft, "require_kernels", _refuse)
    monkeypatch.setattr(ft, "report", lambda *a, **k: None)
    assert models.get_model_class("LlamaForCausalLM").__name__ == "TndLlamaForCausalLM"
    with pytest.raises(_Refused):
        models.get_model_class("DeepseekV4ForCausalLM")


def test_the_fp8_probe_runs_the_check_only_for_a_flashinfer_pair(monkeypatch):
    pytest.importorskip("torch")
    from tnd import flashinfer_attention as fa
    from tnd.serve import _fp8_paged_prefill_verdict
    monkeypatch.setattr(ft, "require_kernels", _refuse)
    monkeypatch.setattr(fa, "flashinfer_available", lambda: True)
    args = types.SimpleNamespace(block_size=16, dtype="auto", device="cuda")
    hf = types.SimpleNamespace(num_attention_heads=32, num_key_value_heads=8, head_dim=80)
    assert "not a FlashInfer pair" in _fp8_paged_prefill_verdict(hf, args)
    monkeypatch.setattr(fa, "FLASHINFER_SUPPORTED", set())  # TND_DISABLE_FLASHINFER=1
    hf.head_dim = 128
    assert "not a FlashInfer pair" in _fp8_paged_prefill_verdict(hf, args)
    monkeypatch.setattr(fa, "FLASHINFER_SUPPORTED", {(128, 16)})
    with pytest.raises(_Refused):
        _fp8_paged_prefill_verdict(hf, args)


def test_torch_from_pypi_has_no_local_tag_and_still_names_its_cuda(monkeypatch):
    # `pip install` takes torch from PyPI, whose version is "2.8.0" (no "+cu128").
    # The variant was None, so the driver-only refusal printed no install command.
    from tnd import lib_facts
    text = {"v": "__version__ = '2.8.0'\ncuda: Optional[str] = '12.8'\n"}
    monkeypatch.setattr(lib_facts, "torch_version_py_text", lambda *a, **k: text["v"])
    monkeypatch.setattr(ft, "_dist_version", lambda d: "2.8.0" if d == "torch" else None)
    assert ft.torch_cuda_variant() == 128
    text["v"] = "__version__ = '2.8.0'\ncuda: Optional[str] = None\n"
    assert ft.torch_cuda_variant() is None
    monkeypatch.setattr(ft, "_dist_version", lambda d: "2.8.0+cpu" if d == "torch" else None)
    assert ft.torch_cuda_variant() is None
    monkeypatch.setattr(ft, "_dist_version", lambda d: "2.8.0+cu129" if d == "torch" else None)
    assert ft.torch_cuda_variant() == 129


# `fetch_prebuilt`: a pip or uvx start installs the prebuilt kernels itself instead of refusing.

class _Run:
    """Records each command; installing the jit-cache makes `_dist_version` find it."""

    def __init__(self, versions, code=0):
        self.cmds, self.versions, self.code = [], versions, code

    def __call__(self, argv, check=False):
        self.cmds.append(argv)
        if self.code == 0 and any(a.startswith("flashinfer-jit-cache==") for a in argv):
            self.versions["flashinfer-jit-cache"] = argv[[a.startswith("flashinfer-jit-cache==")
                                                          for a in argv].index(True)].split("==")[1]
        return types.SimpleNamespace(returncode=self.code)


def _fetch_machine(monkeypatch, tmp_path, **kw):
    _machine(monkeypatch, **kw)
    versions = {"flashinfer-jit-cache": kw.get("jit_cache"), "flashinfer-python": kw.get("flashinfer", "0.6.13")}
    monkeypatch.setattr(ft, "_dist_version", lambda d: versions.get(d))
    monkeypatch.setattr(ft.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(ft, "pip_install", lambda python: ([], f"{python} -m pip install"))
    return versions


def test_no_nvcc_installs_the_prebuilt_kernels_and_the_start_then_passes(monkeypatch, tmp_path):
    versions = _fetch_machine(monkeypatch, tmp_path)
    run = _Run(versions)
    assert ft.fetch_prebuilt(env={}, run=run) is True
    flat = [" ".join(c) for c in run.cmds]
    assert any('flashinfer-jit-cache==0.6.13' in c and "cu128/flashinfer-jit-cache/" in c for c in flat)
    assert not any(c.startswith("export") for c in flat)
    assert ft.startup_check(env={}).level == "ok"


def test_nvcc_without_gpp_also_fetches(monkeypatch, tmp_path):
    versions = _fetch_machine(monkeypatch, tmp_path, nvcc="/usr/local/cuda/bin/nvcc")
    monkeypatch.setattr(ft, "cxx_missing", lambda env=None: ["c++"])
    assert "cannot compile C++" in ft.fetch_reason(env={})
    assert ft.fetch_prebuilt(env={}, run=_Run(versions)) is True


@pytest.mark.parametrize("kw,env", [
    ({}, {ft.PREBUILT_ENV: "0"}),                                   # turned off
    ({"jit_cache": "0.6.13"}, {}),                                  # already installed
    ({"flashinfer": None}, {}),                                     # no FlashInfer
    ({"compiled": ("batch_decode",)}, {}),                          # ops compiled earlier load
    ({}, {"TND_DISABLE_FLASHINFER": "1"}),                          # FlashInfer never loads
    ({"caps": ()}, {}),                                             # nvidia-smi lists no GPU
])
def test_nothing_is_installed_when_the_start_does_not_need_it(monkeypatch, tmp_path, kw, env):
    versions = _fetch_machine(monkeypatch, tmp_path, **kw)
    monkeypatch.setattr(ft, "cxx_missing", lambda env=None: [])
    run = _Run(versions)
    assert ft.fetch_prebuilt(env=env, run=run) is False
    assert run.cmds == []


def test_a_failed_install_leaves_the_refusal_in_place(monkeypatch, tmp_path):
    versions = _fetch_machine(monkeypatch, tmp_path)
    assert ft.fetch_prebuilt(env={}, run=_Run(versions, code=1)) is False
    assert ft.startup_check(env={}).level == "fail"


def test_a_jit_cache_of_another_version_is_replaced(monkeypatch, tmp_path):
    # A re-resolve of iturai-qix moved flashinfer-python back below the jit-cache installed earlier.
    versions = _fetch_machine(monkeypatch, tmp_path, jit_cache="0.6.18+cu128", flashinfer="0.6.13")
    assert "does not match" in ft.fetch_reason(env={})
    run = _Run(versions)
    assert ft.fetch_prebuilt(env={}, run=run) is True
    assert versions["flashinfer-jit-cache"] == "0.6.13"


def test_ranks_of_one_launch_do_not_repeat_a_failed_install(monkeypatch, tmp_path):
    versions = _fetch_machine(monkeypatch, tmp_path)
    launch = {}                                               # the environment every rank inherits
    first = _Run(versions, code=1)
    assert ft.fetch_prebuilt(env=launch, run=first) is False and first.cmds
    assert launch.get(ft.LAUNCH_ENV)
    second = _Run(versions)
    assert ft.fetch_prebuilt(env=dict(launch), run=second) is False and second.cmds == []   # same launch
    # A restart under systemd or as a container's PID 1 keeps the same parent PID but starts with a
    # fresh environment, so it retries.
    third = _Run(versions)
    assert ft.fetch_prebuilt(env={}, run=third) is True


def test_a_file_system_without_flock_still_installs(monkeypatch, tmp_path):
    import fcntl
    versions = _fetch_machine(monkeypatch, tmp_path)

    def no_lock(fd, op):
        raise OSError(37, "No locks available")
    monkeypatch.setattr(fcntl, "flock", no_lock)
    assert ft.fetch_prebuilt(env={}, run=_Run(versions)) is True
