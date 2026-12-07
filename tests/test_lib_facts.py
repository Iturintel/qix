"""CPU tests of `tnd.lib_facts`: the library and driver facts read at engine start,
and the FlashInfer version-check verdict.

The known pairing is the CUDA-13 install of debian/postinst:176-202
(flashinfer-python 0.6.18 and jit-cache 0.6.18 with flashinfer-cubin 0.6.13).
"""
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd import lib_facts as lf  # noqa: E402

ENV = lf.VERSION_CHECK_ENV


def _v(py=None, cubin=None, jit=None):
    return {"flashinfer-python": py, "flashinfer-cubin": cubin, "flashinfer-jit-cache": jit}


def test_flashinfer_verdict_cases():
    # 1. flashinfer-python absent.
    set_env, lines = lf.flashinfer_verdict(_v(), "13.0", {})
    assert set_env == {}
    assert lines == [(logging.INFO, "auto-config: flashinfer = absent -- decode uses "
                                    "paged_attention_v1 (flashinfer_attention.py)")]

    # 2. The packages agree; a missing cubin counts as agreeing. Inherited value kept.
    set_env, lines = lf.flashinfer_verdict(_v("0.6.18", None, "0.6.18+cu130"), "13.0", {})
    assert set_env == {}
    assert lines == [(logging.INFO, "auto-config: flashinfer version check = on (code default) "
                                    "-- the installed FlashInfer packages agree")]
    set_env, lines = lf.flashinfer_verdict(_v("0.6.13", "0.6.13"), "12.8", {ENV: "1"})
    assert set_env == {} and "= off (inherited)" in lines[0][1]

    # 3. The known pairing: set when unset, labelled when inherited.
    known = _v("0.6.18", "0.6.13", "0.6.18+cu130")
    set_env, lines = lf.flashinfer_verdict(known, "13.0", {})
    assert set_env == {ENV: "1"}
    assert lines == [(logging.INFO,
                      "auto-config: flashinfer version check = off (set by auto-config) -- "
                      "flashinfer-python 0.6.18 with flashinfer-cubin 0.6.13 is the pairing "
                      "tnd-setup and debian/postinst install on purpose; FlashInfer's own check would refuse it")]
    set_env, lines = lf.flashinfer_verdict(known, "13.0", {ENV: "1"})
    assert set_env == {} and "= off (inherited)" in lines[0][1]
    # The same pairing under a CUDA-12 torch is the install a cc 10.x GPU gets
    # (flashinfer_toolchain.choose_release); under CUDA 11 it is not.
    set_env, lines = lf.flashinfer_verdict(_v("0.6.18", "0.6.13"), "12.8", {})
    assert set_env == {ENV: "1"} and lines[0][0] == logging.INFO
    set_env, lines = lf.flashinfer_verdict(_v("0.6.18", "0.6.13"), "11.8", {})
    assert set_env == {} and lines[0][0] == logging.WARNING

    # 4. Any other disagreement: a warning, the variable untouched.
    set_env, lines = lf.flashinfer_verdict(_v("0.6.18", "0.6.18", "0.6.13+cu130"), "13.0", {})
    assert set_env == {}
    assert lines == [(logging.WARNING,
                      "auto-config: flashinfer packages disagree (python 0.6.18, cubin 0.6.18, "
                      "jit-cache 0.6.13+cu130) -- with FLASHINFER_DISABLE_VERSION_CHECK=1 FlashInfer "
                      "loads prebuilt ops from another release (scripts/deb/tnd-setup:159); a mixed "
                      "0.6.18/0.6.13 install broke import flashinfer on a node (PLAN item 3b)")]

    # 5. jit-cache built for another CUDA than torch's, on top of case 2.
    set_env, lines = lf.flashinfer_verdict(_v("0.6.13", "0.6.13", "0.6.13+cu128"), "13.0", {})
    assert set_env == {} and len(lines) == 2
    assert lines[1] == (logging.WARNING,
                        "auto-config: flashinfer prebuilt kernels = cu128, torch = cu130 -- prefill "
                        "slower: -27 % gen tok/s measured (1,698 -> 1,239, TTFT p50 496 -> 1,042 ms, "
                        "B200 2026-08-23, scripts/deb/tnd-serve-launch:230-235)")

    # 6. A cu129 cache under a cu128 torch is what tnd-setup picks for a cc 10.x
    # GPU (same CUDA major, newer build): no drift warning.
    set_env, lines = lf.flashinfer_verdict(_v("0.6.18", "0.6.13", "0.6.18+cu129"), "12.8", {})
    assert set_env == {"FLASHINFER_DISABLE_VERSION_CHECK": "1"}
    assert not any("prebuilt kernels" in text for _, text in lines)
    # An older cache of the same major still warns.
    _, lines = lf.flashinfer_verdict(_v("0.6.13", "0.6.13", "0.6.13+cu128"), "12.9", {})
    assert any("prebuilt kernels = cu128, torch = cu129" in text for _, text in lines)

    # apply() writes only an unset variable and never raises on a broken probe.
    md = {"flashinfer-python": "0.6.18", "flashinfer-cubin": "0.6.13",
          "flashinfer-jit-cache": "0.6.18+cu130"}

    def fake_md(name):
        if name in md:
            return md[name]
        raise lf.importlib.metadata.PackageNotFoundError(name)

    def fake_spec(name):
        raise RuntimeError("probe failed")

    env = {}
    assert lf.apply(env, md=fake_md, find_spec=fake_spec, driver_file="/nonexistent") == {}
    env = {ENV: "0"}
    lf.apply(env, md=fake_md, find_spec=lambda n: None, driver_file="/nonexistent")
    assert env == {ENV: "0"}


def test_parse_driver_and_torch_cuda():
    x86 = ("NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.95.05  Tue Sep 23 09:55:41 UTC 2025\n"
           "GCC version:  gcc version 12.3.0\n")
    arm = ("NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  570.172.08  "
           "Release Build  (dvs-builder@U16-I1-N08-12-3)  Fri Jul 18 2025\n")
    assert lf.driver_version(x86) == "580.95.05"
    assert lf.driver_version(arm) == "570.172.08"
    assert lf.driver_version("") is None

    assert lf.torch_cuda("__version__ = '2.9.0+cu130'\ncuda = '13.0'\nhip = None\n") == "13.0"
    assert lf.torch_cuda("from typing import Optional\n"
                         "cuda: Optional[str] = '12.8'\n") == "12.8"


def test_an_sm120_gpu_under_torch_cu128_gets_a_flashinfer_target():
    #, 1x RTX PRO 6000 (12.0), torch 2.8.0+cu128: FlashInfer kept no target arch and the
    # first prefill plan died "FlashInfer requires GPUs with sm75 or higher". 12.0a served.
    assert lf.parse_compute_caps("12.0\n12.0\n") == [(12, 0), (12, 0)]
    assert lf.flashinfer_arch_list([(12, 0)], "12.8", {})[0] == "12.0a"
    assert lf.flashinfer_arch_list([(12, 0), (9, 0), (8, 9)], "12.8", {})[0] == "8.9 9.0a 12.0a"
    # Nothing to do: CUDA >= 12.9 (FlashInfer names it itself), no 12.x GPU, unknown CUDA,
    # or an operator's value.
    assert lf.flashinfer_arch_list([(12, 0)], "12.9", {}) == (None, None)
    assert lf.flashinfer_arch_list([(12, 0)], "13.0", {}) == (None, None)
    assert lf.flashinfer_arch_list([(10, 0), (9, 0)], "12.8", {}) == (None, None)
    assert lf.flashinfer_arch_list([(12, 0)], None, {}) == (None, None)
    assert lf.flashinfer_arch_list([(12, 0)], "12.8", {"FLASHINFER_CUDA_ARCH_LIST": "12.0f"}) == (None, None)


def test_apply_writes_the_arch_list_only_when_unset():
    def fake_md(name):
        return {"torch": "2.8.0", "flashinfer-python": "0.6.17"}.get(name) or (_ for _ in ()).throw(LookupError)

    class Spec:
        submodule_search_locations = []

    env = {}
    out = lf.apply(env, md=fake_md, find_spec=lambda n: None, driver_file="/nonexistent",
                   caps=lambda: [(12, 0)])
    assert "FLASHINFER_CUDA_ARCH_LIST" not in out  # torch CUDA unknown: no guess
    import tempfile
    d = tempfile.mkdtemp()
    open(os.path.join(d, "version.py"), "w").write("cuda: Optional[str] = '12.8'\n")
    Spec.submodule_search_locations = [d]
    out = lf.apply(env, md=fake_md, find_spec=lambda n: Spec() if n == "torch" else None,
                   driver_file="/nonexistent", caps=lambda: [(12, 0)])
    assert out.get("FLASHINFER_CUDA_ARCH_LIST") == "12.0a" and env["FLASHINFER_CUDA_ARCH_LIST"] == "12.0a"
    env2 = {"FLASHINFER_CUDA_ARCH_LIST": "12.0f"}
    lf.apply(env2, md=fake_md, find_spec=lambda n: Spec() if n == "torch" else None,
             driver_file="/nonexistent", caps=lambda: [(12, 0)])
    assert env2["FLASHINFER_CUDA_ARCH_LIST"] == "12.0f"
