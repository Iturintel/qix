"""Triton picks a ptxas that can target the GPU: python/tnd/triton_toolchain.py.

The 2x B300 check of 2026-11-29 (torch 2.8.0+cu128, Triton 3.4.0) failed the
FlashMLA probe and 20 of 37 V4 GPU tests with

    PTXASError: Internal Triton PTX codegen error
    (triton's bundled ptxas --gpu-name=sm_103a, exit 255)

because Triton 3.4's bundled ptxas 12.8 does not know sm_103a and nothing in
python/tnd chose another one. These tests pin the rule that now does, with no GPU:
every probe (ptxas, Triton's knobs, the subprocess compile) is injected. The last
class runs real binaries and skips, saying so, when they are not installed.
"""
from __future__ import annotations

import importlib.util
import logging
import json
import os
import stat
import sys
import sysconfig
import tempfile
import textwrap
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd import triton_toolchain as tt  # noqa: E402

BUNDLED = "/fake/triton/backends/nvidia/bin/ptxas"
WHEEL = "/fake/site/nvidia/cuda_nvcc/bin/ptxas"
CU13 = "/usr/local/cuda-13.0/bin/ptxas"


def fake_run(table):
    """A `run` that answers from {path: (release, known archs)}."""
    def run(argv, env=None, timeout=None):
        path = argv[0]
        if path not in table:
            return -1, "FileNotFoundError"
        release, archs = table[path]
        if argv[1] == "--version":
            return 0, f"Cuda compilation tools, release {release}, V{release}.0\n"
        arch = argv[argv.index("--gpu-name") + 1]
        if arch in archs:
            return 255, "ptxas /dev/null, line 1; fatal   : Missing .version directive"
        return 255, f"ptxas fatal   : Value '{arch}' is not defined for option 'gpu-name'"
    return run


def view(env_var="TRITON_PTXAS_PATH", maps=("12",), bundled=BUNDLED):
    return tt.TritonView(
        version="3.4.0", env_var=env_var, bundled=bundled,
        sm_arch=lambda c: f"sm_{c}{'a' if c >= 90 else ''}",
        ptx_ok=lambda v: v.split(".")[0] in maps, directory="/fake/triton")


def decide(cap, table, cands, *, env=None, compile_result=True, v=None, calls=None):
    def compile_check(env_var, path, c):
        if calls is not None:
            calls.append((env_var, path, c))
        return compile_result, "ok" if compile_result else "PTXASError: boom"
    with mock.patch("os.path.isfile", lambda p: p in table), \
            mock.patch("os.access", lambda p, m: p in table):
        return tt.decide(cap, v or view(), env or {}, cands, run=fake_run(table),
                         compile_check=compile_check, cache={})


class TruthTableTest(unittest.TestCase):
    """The rule of a
    replacement is chosen only when it is NEEDED and USABLE. The four rows were the
    bash table in tests/test_delivery_abi_activation.py::TritonPtxasTest."""

    def _row(self, need: bool, usable: bool):
        bundled_archs = ("sm_90a", "sm_100a") if need else ("sm_90a", "sm_100a", "sm_103a")
        table = {BUNDLED: ("12.8", bundled_archs),
                 WHEEL: ("12.9" if usable else "13.0", ("sm_100a", "sm_103a"))}
        return decide((10, 3), table, [(tt.WHEEL, WHEEL)])

    def test_needed_and_usable_chooses_the_candidate(self):
        d = self._row(True, True)
        self.assertEqual((tt.WHEEL, WHEEL, "12.9"), (d.source, d.path, d.version))
        self.assertTrue(d.needed and d.exports)
        self.assertEqual(f"export TRITON_PTXAS_PATH={WHEEL}", d.export_line())

    def test_needed_but_unusable_chooses_nothing_and_names_the_fix(self):
        d = self._row(True, False)
        self.assertEqual(tt.NONE, d.source)
        self.assertFalse(d.exports)
        self.assertIn("cannot map", d.reason)
        self.assertIn("nvidia-cuda-nvcc-cu12>=12.9", d.reason)
        self.assertIn("torch>=2.10", d.reason)

    def test_not_needed_keeps_the_bundled_ptxas_even_when_another_is_usable(self):
        d = self._row(False, True)
        self.assertEqual((tt.BUNDLED, BUNDLED), (d.source, d.path))
        self.assertFalse(d.exports)

    def test_not_needed_and_unusable_keeps_the_bundled_ptxas(self):
        d = self._row(False, False)
        self.assertEqual(tt.BUNDLED, d.source)

    def test_a_candidate_that_rejects_the_arch_is_not_usable(self):
        table = {BUNDLED: ("12.8", ("sm_100a",)), WHEEL: ("12.8", ("sm_100a",))}
        d = decide((10, 3), table, [(tt.WHEEL, WHEEL)])
        self.assertEqual(tt.NONE, d.source)
        self.assertIn("rejects sm_103a", d.reason)

    def test_a_candidate_whose_test_compile_fails_is_not_usable(self):
        """The GB300 case of vLLM #30245: the version table and the arch probe pass,
        and Triton's code still does not assemble."""
        table = {BUNDLED: ("12.8", ("sm_100a",)), WHEEL: ("12.9", ("sm_103a",))}
        d = decide((10, 3), table, [(tt.WHEEL, WHEEL)], compile_result=False)
        self.assertEqual(tt.NONE, d.source)
        self.assertIn("test compile failed", d.reason)

    def test_the_first_usable_candidate_wins_in_order(self):
        """Triton 3.4 cannot map the CUDA 13 toolkit; the 12.9 wheel after it wins."""
        table = {BUNDLED: ("12.8", ("sm_100a",)), CU13: ("13.0", ("sm_103a",)),
                 WHEEL: ("12.9", ("sm_103a",))}
        d = decide((10, 3), table, [(tt.SYSTEM, CU13), (tt.WHEEL, WHEEL)])
        self.assertEqual(WHEEL, d.path)

    def test_the_compile_runs_with_the_variable_triton_reads(self):
        calls = []
        table = {BUNDLED: ("12.8", ("sm_100a",)), WHEEL: ("12.9", ("sm_103a",))}
        decide((10, 3), table, [(tt.WHEEL, WHEEL)], calls=calls,
               v=view(env_var="TRITON_PTXAS_BLACKWELL_PATH"))
        self.assertEqual([("TRITON_PTXAS_BLACKWELL_PATH", WHEEL, 103)], calls)

    def test_a_b200_never_gets_an_override(self):
        """2026-08-23: ptxas 13.0 forced onto a B200 served 0/200 requests."""
        table = {BUNDLED: ("12.8", ("sm_100a",)), CU13: ("13.0", ("sm_100a",))}
        d = decide((10, 0), table, [(tt.SYSTEM, CU13)])
        self.assertEqual(tt.BUNDLED, d.source)


class OverrideTest(unittest.TestCase):

    def test_an_operator_value_is_respected_and_labelled(self):
        table = {BUNDLED: ("12.8", ("sm_100a",)), "/opt/my/ptxas": ("12.9", ("sm_103a",))}
        env = {"TRITON_PTXAS_PATH": "/opt/my/ptxas"}
        d = decide((10, 3), table, [(tt.WHEEL, WHEEL)], env=env)
        self.assertEqual((tt.OVERRIDE, "/opt/my/ptxas"), (d.source, d.path))
        self.assertIn("not chosen by auto-config", d.reason)

    def test_apply_does_not_overwrite_an_operator_value(self):
        d = tt.Decision(env_var="TRITON_PTXAS_PATH", path=WHEEL, version="12.9", reason="r",
                        source=tt.WHEEL, arch="sm_103a", needed=True)
        env = {"TRITON_PTXAS_PATH": "/opt/my/ptxas"}
        saved = dict(tt._APPLIED)
        try:
            with mock.patch.object(tt, "select_ptxas", return_value=d):
                tt._APPLIED.update(decision=None, done=False, logged=False)
                tt.apply(env=env, capability=(10, 3))
            self.assertEqual("/opt/my/ptxas", env["TRITON_PTXAS_PATH"])
            with mock.patch.object(tt, "select_ptxas", return_value=d):
                env2 = {}
                tt.apply(env=env2, capability=(10, 3))
            self.assertEqual(WHEEL, env2["TRITON_PTXAS_PATH"])
        finally:
            tt._APPLIED.clear()
            tt._APPLIED.update(saved)


class KnobTest(unittest.TestCase):
    """The variable and the bundled binary come from Triton, not a version table."""

    @staticmethod
    def _knobs(tmp, names, get_ptxas_takes_arch, default_path=False):
        """Triton's knobs. ``default_path=False`` is the 3.4 shape (a ``default()``
        method); True is the 3.5/3.6 shape (a ``default_path`` attribute and no
        ``default``, knobs.py of v3.5.0 and v3.6.0)."""
        if default_path:
            class env_nvidia_tool:  # noqa: N801 -- Triton's own spelling
                def __init__(self, binary):
                    self.binary = binary
                    self.key = f"TRITON_{binary.upper().replace('-', '_')}_PATH"
                    self.default_path = os.path.join(tmp, binary)
        else:
            class env_nvidia_tool:  # noqa: N801 -- Triton's own spelling
                def __init__(self, binary):
                    self.binary = binary
                    self.key = f"TRITON_{binary.upper().replace('-', '_')}_PATH"

                def default(self):
                    return os.path.join(tmp, self.binary)

        attrs = {n.replace("-", "_"): env_nvidia_tool(n) for n in names}
        nvidia_cls = type("nvidia_knobs", (), attrs)
        knobs = types.SimpleNamespace(env_nvidia_tool=env_nvidia_tool, nvidia=nvidia_cls())
        for n in names:
            open(os.path.join(tmp, n), "w").close()

        def tool(d):
            return types.SimpleNamespace(path=os.path.join(tmp, d.binary), version="12.8")
        if get_ptxas_takes_arch:
            def get_ptxas(arch):
                return tool(attrs["ptxas_blackwell"] if arch >= 100 else attrs["ptxas"])
        else:
            def get_ptxas():
                return tool(attrs["ptxas"])
        return knobs, types.SimpleNamespace(get_ptxas=get_ptxas)

    def test_triton_3_4_reads_TRITON_PTXAS_PATH_on_every_arch(self):
        with tempfile.TemporaryDirectory() as td:
            knobs, comp = self._knobs(td, ["ptxas"], False)
            for cap in (90, 100, 103):
                env, path = tt.ptxas_knob(knobs, comp, cap, {})
                self.assertEqual("TRITON_PTXAS_PATH", env)
                self.assertEqual(os.path.join(td, "ptxas"), path)

    def test_triton_3_6_reads_the_blackwell_variable_from_arch_100(self):
        with tempfile.TemporaryDirectory() as td:
            knobs, comp = self._knobs(td, ["ptxas", "ptxas-blackwell"], True)
            self.assertEqual("TRITON_PTXAS_BLACKWELL_PATH",
                             tt.ptxas_knob(knobs, comp, 103, {})[0])
            self.assertEqual(os.path.join(td, "ptxas-blackwell"),
                             tt.ptxas_knob(knobs, comp, 103, {})[1])
            self.assertEqual("TRITON_PTXAS_PATH", tt.ptxas_knob(knobs, comp, 90, {})[0])

    def test_triton_3_5_and_3_6_knobs_have_default_path_not_default(self):
        with tempfile.TemporaryDirectory() as td:
            knobs, comp = self._knobs(td, ["ptxas", "ptxas-blackwell"], True, default_path=True)
            self.assertFalse(hasattr(knobs.nvidia.ptxas, "default"))
            self.assertEqual(("TRITON_PTXAS_BLACKWELL_PATH", os.path.join(td, "ptxas-blackwell")),
                             tt.ptxas_knob(knobs, comp, 103, {}))
            self.assertEqual(("TRITON_PTXAS_PATH", os.path.join(td, "ptxas")),
                             tt.ptxas_knob(knobs, comp, 90, {}))
            knobs, comp = self._knobs(td, ["ptxas"], True, default_path=True)
            self.assertEqual(("TRITON_PTXAS_PATH", os.path.join(td, "ptxas")),
                             tt.ptxas_knob(knobs, comp, 103, {}))

    def test_triton_3_6_on_cc_10_3_keeps_its_blackwell_ptxas(self):
        """3.6 reads ptxas-blackwell (12.9) for arch >= 100; it accepts sm_103a, so
        nothing is exported and nothing refuses, even with no other ptxas."""
        with tempfile.TemporaryDirectory() as td:
            knobs, comp = self._knobs(td, ["ptxas", "ptxas-blackwell"], True, default_path=True)
            env_var, bundled = tt.ptxas_knob(knobs, comp, 103, {})
        table = {bundled: ("12.9", ("sm_100a", "sm_103a")),
                 os.path.join(td, "ptxas"): ("12.8", ("sm_100a",))}
        v = dataclass_replace(view(env_var=env_var, bundled=bundled), version="3.6.0")
        d = decide((10, 3), table, [], v=v)
        self.assertEqual((tt.BUNDLED, bundled, "TRITON_PTXAS_BLACKWELL_PATH"),
                         (d.source, d.path, d.env_var))
        self.assertFalse(d.needed or d.exports)
        self.assertIsNone(tt.refusal_for("X", d))

    def test_asking_triton_clears_and_restores_the_variables(self):
        with tempfile.TemporaryDirectory() as td:
            knobs, comp = self._knobs(td, ["ptxas", "ptxas-blackwell"], True)
            env = {"TRITON_PTXAS_BLACKWELL_PATH": "/user/ptxas"}
            tt.ptxas_knob(knobs, comp, 103, env)
            self.assertEqual({"TRITON_PTXAS_BLACKWELL_PATH": "/user/ptxas"}, env)


class RefusalTest(unittest.TestCase):
    NONE = tt.Decision(env_var="TRITON_PTXAS_PATH", path=None, version=None,
                       reason="Triton 3.4.0's bundled ptxas 12.8 rejects sm_103a and no "
                              f"other ptxas is usable (no candidate ptxas found). Fix: {tt.FIX_HINT}",
                       source=tt.NONE, arch="sm_103a", needed=True)

    def setUp(self):
        self.saved = dict(tt._APPLIED)
        tt._APPLIED.update(decision=self.NONE, done=True, logged=True)

    def tearDown(self):
        tt._APPLIED.clear()
        tt._APPLIED.update(self.saved)

    def test_a_v4_model_refuses_before_its_module_loads(self):
        from tnd import models
        with mock.patch("importlib.import_module") as imp:
            with self.assertRaises(tt.TritonToolchainRefusal) as cm:
                models.get_model_class("DeepseekV4ForCausalLM")
            imp.assert_not_called()
        msg = str(cm.exception)
        self.assertTrue(msg.startswith("auto-config: refused -- DeepseekV4ForCausalLM"))
        self.assertIn("nvidia-cuda-nvcc-cu12>=12.9", msg)

    def test_a_model_that_does_not_need_triton_still_loads(self):
        from tnd import models
        fake = types.SimpleNamespace(TndLlamaForCausalLM=object)
        with mock.patch("importlib.import_module", return_value=fake):
            self.assertIs(object, models.get_model_class("LlamaForCausalLM"))

    def test_no_refusal_with_a_usable_or_absent_decision(self):
        self.assertIsNone(tt.refusal_for("X", dataclass_replace(self.NONE, source=tt.WHEEL)))
        tt._APPLIED.update(decision=None)
        self.assertIsNone(tt.refusal_for("X"))


def dataclass_replace(d, **kw):
    import dataclasses
    return dataclasses.replace(d, **kw)


class CacheAndLogTest(unittest.TestCase):

    def test_the_decision_is_cached_in_process_and_on_disk(self):
        table = {BUNDLED: ("12.8", ("sm_100a",)), WHEEL: ("12.9", ("sm_103a",))}
        calls = []

        def compile_check(env_var, path, c):
            calls.append(path)
            return True, "ok"
        with tempfile.TemporaryDirectory() as td, \
                mock.patch("os.path.isfile", lambda p: p in table), \
                mock.patch("os.access", lambda p, m: p in table):
            env = {"TRITON_CACHE_DIR": td}
            for _ in range(2):
                d = tt.select_ptxas((10, 3), env=env, view=view(), cands=[(tt.WHEEL, WHEEL)],
                                    run=fake_run(table), compile_check=compile_check)
            self.assertEqual(1, len(calls))
            tt._PROCESS.clear()  # a new process on the same host
            d2 = tt.select_ptxas((10, 3), env=env, view=view(), cands=[(tt.WHEEL, WHEEL)],
                                 run=fake_run(table), compile_check=compile_check)
            self.assertEqual(1, len(calls))
            self.assertEqual(d, d2)
            self.assertIn("tnd-ptxas-select.json", os.listdir(td))
            # A child process sees the variable its parent exported: still auto-config's choice.
            tt._PROCESS.clear()
            d3 = tt.select_ptxas((10, 3), env={**env, "TRITON_PTXAS_PATH": WHEEL}, view=view(),
                                 cands=[(tt.WHEEL, WHEEL)], run=fake_run(table),
                                 compile_check=compile_check)
            self.assertEqual(tt.WHEEL, d3.source)
            self.assertIn("inherited", d3.reason)

    def test_a_timed_out_probe_is_not_kept_and_the_next_start_retries(self):
        table = {BUNDLED: ("12.8", ("sm_100a",)), WHEEL: ("12.9", ("sm_103a",))}
        answers = [(False, "TimeoutExpired: 120 s", True), (True, "ok", False)]
        calls = []

        def compile_check(env_var, path, c):
            calls.append(path)
            return answers[len(calls) - 1]
        with tempfile.TemporaryDirectory() as td, \
                mock.patch("os.path.isfile", lambda p: p in table), \
                mock.patch("os.access", lambda p, m: p in table):
            env = {"TRITON_CACHE_DIR": td}
            tt._PROCESS.clear()
            d = tt.select_ptxas((10, 3), env=env, view=view(), cands=[(tt.WHEEL, WHEEL)],
                                run=fake_run(table), compile_check=compile_check)
            self.assertEqual(tt.NONE, d.source)
            with open(os.path.join(td, "tnd-ptxas-select.json")) as f:
                disk = json.load(f)
            self.assertEqual({}, disk["decisions"])
            self.assertEqual({}, disk["compiles"])
            tt._PROCESS.clear()  # a new process on the same host
            d2 = tt.select_ptxas((10, 3), env=env, view=view(), cands=[(tt.WHEEL, WHEEL)],
                                 run=fake_run(table), compile_check=compile_check)
            self.assertEqual((tt.WHEEL, WHEEL), (d2.source, d2.path))
            self.assertEqual(2, len(calls))
        tt._PROCESS.clear()

    def test_no_gpu_means_no_decision(self):
        self.assertIsNone(tt.select_ptxas(None, env={"CUDA_VISIBLE_DEVICES": ""}))

    def test_one_log_line_in_the_auto_config_form(self):
        d = tt.Decision(env_var="TRITON_PTXAS_PATH", path=WHEEL, version="12.9",
                        reason="Triton 3.4.0's bundled ptxas 12.8 rejects sm_103a; ...",
                        source=tt.WHEEL, arch="sm_103a", needed=True)
        self.assertEqual(f"auto-config: triton ptxas = {WHEEL} (12.9), Triton 3.4.0's bundled "
                         "ptxas 12.8 rejects sm_103a; ...", d.log_line())
        log = logging.getLogger("test.triton_toolchain")
        log.propagate = False
        records = []
        h = logging.Handler()
        h.emit = records.append
        log.addHandler(h)
        log.setLevel(logging.INFO)
        saved = dict(tt._APPLIED)
        try:
            tt._APPLIED.update(decision=None, done=False, logged=False)
            with mock.patch.object(tt, "select_ptxas", return_value=d):
                tt.apply(env={}, capability=(10, 3), log=log)
                tt.apply(env={}, capability=(10, 3), log=log)
                tt.report(log)
            self.assertEqual([d.log_line()], [r.getMessage() for r in records])
        finally:
            tt._APPLIED.clear()
            tt._APPLIED.update(saved)


class PtxasStubTest(unittest.TestCase):
    """The arch probe against a stub binary with the real ptxas's two answers
    (moved from tests/test_bench_cuda_env_ptxas.py::PtxasProbeSemanticsTest)."""

    @staticmethod
    def _stub(tmp, known, release):
        path = os.path.join(tmp, "ptxas")
        with open(path, "w") as f:
            f.write(textwrap.dedent(f"""\
                #!/usr/bin/env bash
                if [ "$1" = "--version" ]; then
                  echo "Cuda compilation tools, release {release}, V{release}.0"; exit 0
                fi
                arch=""
                while [ $# -gt 0 ]; do
                  case "$1" in --gpu-name) arch="$2"; shift 2 ;; *) shift ;; esac
                done
                for a in {' '.join(known)}; do
                  [ "$arch" = "$a" ] && {{ echo "fatal : Missing .version directive" >&2; exit 255; }}
                done
                echo "ptxas fatal   : Value '$arch' is not defined for option 'gpu-name'" >&2
                exit 255
            """))
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
        return path

    def test_both_answers_exit_255_and_the_message_decides(self):
        with tempfile.TemporaryDirectory() as td:
            px = self._stub(td, ("sm_90a", "sm_100a"), "12.8")
            self.assertFalse(tt.rejects_arch(px, "sm_100a"))
            self.assertTrue(tt.rejects_arch(px, "sm_103a"))
            self.assertEqual("12.8", tt.ptxas_version(px))


def _real_binaries():
    spec = importlib.util.find_spec("triton")
    if spec is None or not spec.submodule_search_locations:
        return None
    tdir = list(spec.submodule_search_locations)[0]
    bundled = os.path.join(tdir, "backends", "nvidia", "bin", "ptxas")
    wheel = os.path.join(sysconfig.get_paths()["purelib"], "nvidia", "cuda_nvcc", "bin", "ptxas")
    if not (os.path.isfile(bundled) and os.path.isfile(wheel)):
        return None
    if tt.ptxas_version(bundled) != "12.8" or tt.ptxas_version(wheel) != "12.9":
        return None
    return bundled, wheel


@unittest.skipIf(_real_binaries() is None,
                 "SKIPPED: needs Triton's bundled ptxas 12.8 and the nvidia-cuda-nvcc-cu12 "
                 "12.9 wheel in this interpreter (torch 2.8 venv + `pip install "
                 "nvidia-cuda-nvcc-cu12==12.9.*`)")
class RealBinaryTest(unittest.TestCase):
    """The B300 case with the real binaries, no GPU: the decision is computed for
    capability 10.3 by asking the installed Triton and compiling for real."""

    def test_bundled_rejects_sm_103a_and_the_wheel_is_chosen(self):
        bundled, wheel = _real_binaries()
        self.assertTrue(tt.rejects_arch(bundled, "sm_103a"))
        self.assertFalse(tt.rejects_arch(wheel, "sm_103a"))
        with tempfile.TemporaryDirectory() as td:
            env = {k: v for k, v in os.environ.items() if not k.startswith("TRITON_PTXAS")}
            env["TRITON_CACHE_DIR"] = td
            tt._PROCESS.clear()
            d = tt.select_ptxas((10, 3), env=env)
        self.assertEqual((tt.WHEEL, "12.9", "sm_103a"), (d.source, d.version, d.arch))
        self.assertEqual(os.path.realpath(wheel), os.path.realpath(d.path))
        tt._PROCESS.clear()
        with tempfile.TemporaryDirectory() as td:
            d100 = tt.select_ptxas((10, 0), env={**env, "TRITON_CACHE_DIR": td})
        self.assertEqual(tt.BUNDLED, d100.source)


class LauncherCheckTest(unittest.TestCase):
    """a host that cannot build Triton's C launcher refuses at start, not on the first request."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.inc = os.path.join(self.tmp, "include")
        os.makedirs(self.inc)
        self.bin = os.path.join(self.tmp, "bin")
        os.makedirs(self.bin)

    def _tool(self, name):
        path = os.path.join(self.bin, name)
        with open(path, "w") as f:
            f.write("#!/bin/sh\n")
        os.chmod(path, 0o755)

    def _refusal(self, env, headers=True):
        if headers:
            open(os.path.join(self.inc, "Python.h"), "w").close()
        env = {"PATH": self.bin, **env}
        with mock.patch.object(tt, "python_include_dir", return_value=self.inc), \
                mock.patch.object(tt, "detect_capability", return_value=(8, 9)), \
                mock.patch.object(tt.importlib.util, "find_spec", return_value=object()):
            return tt.launcher_refusal(env), env

    def test_no_python_h_refuses_with_the_fix(self):
        self._tool("gcc")
        why, env = self._refusal({}, headers=False)
        self.assertIn("no Python.h", why)
        self.assertIn("python3-dev", why)
        with mock.patch.object(tt, "launcher_refusal", return_value=why):
            with self.assertRaises(tt.TritonToolchainRefusal) as cm:
                tt.require_launcher(env)
            self.assertIn(tt.LAUNCHER_CHECK_ENV + "=warn", str(cm.exception))
            with self.assertLogs("tnd.triton_toolchain", logging.WARNING):
                tt.require_launcher({**env, tt.LAUNCHER_CHECK_ENV: "warn"})

    def test_plain_cc_is_not_a_compiler_triton_uses(self):
        self._tool("cc")
        why, _ = self._refusal({})
        self.assertIn("no C compiler", why)
        self.assertNotIn("Python.h", why)

    def test_gcc_clang_or_cc_variable_with_headers_passes(self):
        self._tool("clang")
        self.assertIsNone(self._refusal({})[0])
        self.assertIsNone(self._refusal({"CC": "/opt/x/cc"})[0])

    def test_no_gpu_never_refuses(self):
        with mock.patch.object(tt, "detect_capability", return_value=None), \
                mock.patch.object(tt, "launcher_missing", return_value=["no C compiler (CC, gcc or clang)"]):
            self.assertIsNone(tt.launcher_refusal({"PATH": self.bin}))

    def test_debian_posix_local_reads_as_posix_prefix(self):
        with mock.patch.object(tt.sysconfig, "get_default_scheme", return_value="posix_local", create=True), \
                mock.patch.object(tt.sysconfig, "get_paths", side_effect=lambda scheme: {"include": "/i/" + scheme}):
            self.assertEqual("/i/posix_prefix", tt.python_include_dir())


if __name__ == "__main__":
    unittest.main()
