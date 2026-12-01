"""ABI-selection contract tests for the sglang-tnd integration.

These pin the two defects that would each silently disable acceleration or,
worse, load a wrong-ABI shared object under SGLang's torch:

  1. ``abi_variants.json`` is a DICT envelope (``{"variants":[...],"default":...}``)
     emitted by ``debian/rules``, NOT a bare list. Parsing it as a list makes
     ``_select_abi_variant`` return None on every real manifest, which falls the
     loader back to the postinst symlink -- matched to the SYSTEM python's torch,
     not the SGLang venv's.
  2. ABI keys encode a CUDA axis. Every shipped variant is built cu128; handing a
     cu128 .so to a cu13x torch fails dlopen or crashes at launch.

Runs on CPU with a stubbed torch -- no GPU, no sglang, no DEB required.
"""

from __future__ import annotations

import json
import importlib
import multiprocessing
import os
import queue as queue_mod
import sys
import tempfile
import types
import unittest
from pathlib import Path

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PKG = os.path.join(_REPO, "integrations", "sglang-tnd")

# Mirrors debian/rules' emitted shape exactly.
_MANIFEST_DOC = {
    "variants": [
        {
            "torch_abi": "cu128-torch2.8",
            "torch_version": "2.8.0",
            "cuda": "12.8",
            "path": "/opt/tnd/abi/cu128-torch2.8/libtnd_paged_cuda.so",
            "sha256": "a" * 64,
        },
        {
            "torch_abi": "cu128-torch2.11",
            "torch_version": "2.11.0",
            "cuda": "12.8",
            "path": "/opt/tnd/abi/cu128-torch2.11/libtnd_paged_cuda.so",
            "sha256": "b" * 64,
        },
    ],
    "default": "cu128-torch2.8",
}

_T211 = "/opt/tnd/abi/cu128-torch2.11/libtnd_paged_cuda.so"
_T211_CU130 = "/opt/tnd/abi/cu130-torch2.11/libtnd_paged_cuda.so"

# The post-`build-accel-abi-cu130` manifest: SAME torch version, two CUDA
# builds. cu128 is listed FIRST on purpose so an order-dependent selector picks
# the wrong one for a +cu130 host.
_MANIFEST_DOC_DUAL_CUDA = {
    "variants": _MANIFEST_DOC["variants"]
    + [
        {
            "torch_abi": "cu130-torch2.11",
            "torch_version": "2.11.0",
            "cuda": "13.0",
            "path": _T211_CU130,
            "sha256": "c" * 64,
        },
    ],
    "default": "cu128-torch2.8",
}


def _install_torch_stub(capability=None):
    """Stub torch. ``capability`` is a ``(major, minor)`` tuple, or None for no CUDA.

    Default None preserves the behaviour every pre-existing caller relies on:
    ``torch.cuda`` is absent entirely, which is exactly what a CPU CI host looks
    like to the arch probes in ``sglang_tnd``.
    """
    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.__version__ = "2.11.0+cu128"
    torch.version = types.SimpleNamespace(cuda="12.8")
    if capability is not None:
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda *a, **k: capability,
        )
    torch.ops = types.SimpleNamespace()
    torch.Tensor = type("Tensor", (), {})
    for name in ("float16", "bfloat16", "int8", "float32", "float8_e4m3fn",
                 "uint8"):
        setattr(torch, name, name)
    nn = types.ModuleType("torch.nn")
    nn.Module = type("Module", (), {})
    torch.nn = nn
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = nn
    return torch


def _install_ops_stub(capability=None, fp8=False):
    """Stub ``sglang_tnd._ops``. The real one dlopens libtnd_paged_cuda.so.

    ``gpu_cap`` is derived from the SAME ``capability`` the torch stub was built
    with, so a test cannot describe an sm_90 device to one probe and a CPU host
    to the other -- which is how the placement table would resolve to a kernel
    the test did not intend, silently.

    ``fp8`` defaults False: every pre-existing test in this file is about the
    INT8 wedge, and a stub claiming FP8 ops on sm_90 would flip those cases onto
    the FP8 path and quietly change what they assert.
    """
    fake_ops = types.ModuleType("sglang_tnd._ops")
    fake_ops.load_tnd_ops = lambda: None
    fake_ops.has_int8_ops = lambda: True
    fake_ops.verify_int8_kernel_live = lambda: None
    fake_ops.has_fp8_ops = lambda: fp8
    fake_ops.verify_fp8_kernel_live = lambda: None
    fake_ops.gpu_cap = lambda: (
        0 if capability is None else capability[0] * 10 + capability[1]
    )
    fake_ops.select_fp8_gemm = lambda: (lambda *a, **k: None, "stub")
    sys.modules["sglang_tnd._ops"] = fake_ops
    return fake_ops


class SglangTndAbiSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved = {k: sys.modules.get(k) for k in ("torch", "torch.nn")}
        cls.torch = _install_torch_stub()
        if _PKG not in sys.path:
            sys.path.insert(0, _PKG)
        from sglang_tnd import _ops  # noqa: E402

        cls._ops = _ops

    @classmethod
    def tearDownClass(cls):
        for k, v in cls._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def setUp(self):
        self.torch.__version__ = "2.11.0+cu128"
        self.torch.version.cuda = "12.8"
        self._tmp = []

    def tearDown(self):
        for p in self._tmp:
            try:
                os.unlink(p)
            except OSError:
                pass

    def _manifest(self, doc):
        fh = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(doc, fh)
        fh.close()
        self._tmp.append(fh.name)
        self._ops._MANIFEST = fh.name
        return fh.name

    def test_dict_envelope_is_parsed(self):
        """REGRESSION: the real manifest is a dict, not a list."""
        self._manifest(_MANIFEST_DOC)
        self.assertEqual(
            self._ops._select_abi_variant(),
            _T211,
            "dict-envelope manifest must yield the torch-2.11 variant; returning "
            "None here means ABI selection is dead code and the loader silently "
            "falls back to the system-torch symlink",
        )

    def test_bare_list_manifest_tolerated(self):
        self._manifest(_MANIFEST_DOC["variants"])
        self.assertEqual(self._ops._select_abi_variant(), _T211)

    def test_cross_cuda_fallback_when_sole_candidate(self):
        """CUDA major is a PREFERENCE, not a hard filter.

        When cu128-torch2.11 is the only torch-2.11 variant, a CUDA-13 host
        still gets it: returning None would be strictly worse than letting the
        caller's real ``load_library`` probe produce the actual dlerror. This
        is the pre-cu130 behaviour and must not regress.
        """
        self._manifest(_MANIFEST_DOC)
        self.torch.version.cuda = "13.0"  # CUDA-13 host (e.g. SGLang 0.5.16)
        self.assertEqual(
            self._ops._select_abi_variant(),
            _T211,
            "with no cu13x variant shipped, the torch-2.11 match must still be "
            "offered; a hard CUDA filter would return None and disable accel "
            "before the loader ever reports why",
        )

    def test_prefers_matching_cuda_major_over_manifest_order(self):
        """THE run-30838471793 regression.

        Two variants share torch 2.11 and differ only in CUDA. A cu128-built
        .so carries ``DT_NEEDED libcudart.so.12``, which a torch +cu130 venv
        does not ship -- so it cannot dlopen at all. Selection must key on the
        CUDA major, NOT on manifest order (cu128 is deliberately listed first
        here, so an order-dependent implementation picks wrong and fails).
        """
        self._manifest(_MANIFEST_DOC_DUAL_CUDA)
        self.torch.__version__ = "2.11.0+cu130"
        self.torch.version.cuda = "13.0"
        self.assertEqual(
            self._ops._select_abi_variant(),
            _T211_CU130,
            "a torch +cu130 venv must get the cu130 variant; picking the "
            "cu128 one reproduces the vllm_accel dlopen failure",
        )

    def test_prefers_matching_cuda_major_cu12_host(self):
        """The mirror: a cu128 venv must not be handed the cu130 .so."""
        self._manifest(_MANIFEST_DOC_DUAL_CUDA)
        self.torch.__version__ = "2.11.0+cu128"
        self.torch.version.cuda = "12.8"
        self.assertEqual(self._ops._select_abi_variant(), _T211)

    def test_cuda_preference_applies_to_nearest_lower_match(self):
        """The nearest-lower-torch path must also respect the CUDA axis."""
        self._manifest(_MANIFEST_DOC_DUAL_CUDA)
        self.torch.__version__ = "2.12.0+cu130"  # no exact 2.12 variant
        self.torch.version.cuda = "13.0"
        self.assertEqual(self._ops._select_abi_variant(), _T211_CU130)

    def test_cpu_only_torch_has_no_cuda_preference(self):
        """``torch.version.cuda`` is None on a CPU build -- must not crash."""
        self._manifest(_MANIFEST_DOC_DUAL_CUDA)
        self.torch.__version__ = "2.11.0"
        self.torch.version.cuda = None
        self.assertIn(
            self._ops._select_abi_variant(), (_T211, _T211_CU130)
        )

    def test_nearest_lower_same_major_fallback(self):
        self._manifest(_MANIFEST_DOC)
        self.torch.__version__ = "2.12.0+cu128"
        self.assertEqual(self._ops._select_abi_variant(), _T211)

    def test_never_crosses_torch_major(self):
        """libtorch's C++ ABI breaks across majors -- no cross-major fallback."""
        self._manifest(_MANIFEST_DOC)
        self.torch.__version__ = "3.0.0+cu128"
        self.assertIsNone(self._ops._select_abi_variant())

    def test_missing_manifest_returns_none(self):
        self._ops._MANIFEST = "/nonexistent/abi_variants.json"
        self.assertIsNone(self._ops._select_abi_variant())

    def test_corrupt_manifest_returns_none(self):
        fh = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        fh.write("{not valid json")
        fh.close()
        self._tmp.append(fh.name)
        self._ops._MANIFEST = fh.name
        self.assertIsNone(self._ops._select_abi_variant())


class SglangTndProjNamesTest(unittest.TestCase):
    """The wrapped set must match the vLLM plugin's for an apples-to-apples datum."""

    def test_default_proj_names_match_vllm_plugin(self):
        vllm_model = os.path.join(
            _REPO, "integrations", "vllm-tnd-decoder", "vllm_tnd_decoder", "model.py"
        )
        with open(vllm_model, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("_PROJ_NAMES"):
                    vllm_names = set(
                        n.strip().strip("\"'")
                        for n in line.split("=", 1)[1].strip().strip("()").split(",")
                        if n.strip()
                    )
                    break
            else:
                self.fail("could not locate _PROJ_NAMES in the vLLM plugin")

        sglang_patch = os.path.join(_PKG, "sglang_tnd", "patch.py")
        with open(sglang_patch, "r", encoding="utf-8") as fh:
            src = fh.read()
        block = src.split("_DEFAULT_PROJ_NAMES = (", 1)[1].split(")", 1)[0]
        sglang_names = set(
            n.strip().strip("\"'") for n in block.split(",") if n.strip().strip("\"'")
        )

        self.assertEqual(
            sglang_names,
            vllm_names,
            "sglang-tnd's default wrapped set must equal the vLLM plugin's. The "
            "success metric is '+20.4% matching vLLM because structural dimensions "
            "are strictly identical' -- that requires an identical wrapped set.",
        )


def _install_sglang_loader_stub():
    """Stub just enough of ``sglang.srt`` for ``_hook_model_loader`` to succeed.

    The real hook target is
    ``sglang.srt.model_executor.model_runner_components.load_model_utils
    .load_model_with_memory_saver``; providing it lets ``install()`` complete in
    a child interpreter that has no sglang installed.
    """
    chain = [
        "sglang",
        "sglang.srt",
        "sglang.srt.model_executor",
        "sglang.srt.model_executor.model_runner_components",
        "sglang.srt.model_executor.model_runner_components.load_model_utils",
    ]
    parent = None
    for name in chain:
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
        if parent is not None:
            setattr(parent, name.rsplit(".", 1)[1], mod)
        parent = mod

    def load_model_with_memory_saver(*args, **kwargs):
        raise AssertionError("the stub loader must never be invoked in tests")

    parent.load_model_with_memory_saver = load_model_with_memory_saver


def _spawn_child_check(pkg_dir, set_env, result_queue):
    """Spawned-child entry: replicate a fresh SGLang worker interpreter.

    Mirrors exactly what the ``tnd_sglang_accel.pth`` hook does at interpreter
    startup: with ``TND_SGLANG_ACCEL`` set, ``import sglang_tnd`` must arm the
    patch (module-bottom ``_install_if_env()`` -> ``install()``); unset, the
    same import must stay inert so the stock `sglang` control arm is honest.
    """
    os.environ.pop("TND_SGLANG_ACCEL", None)  # neutralize any inherited value
    if set_env:
        os.environ["TND_SGLANG_ACCEL"] = "1"
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    _install_torch_stub()
    _install_sglang_loader_stub()
    # Pre-register a fake sglang_tnd._ops: the real module would try to resolve
    # and dlopen libtnd_paged_cuda.so, which does not exist on a CI host. The
    # import system picks this up for `from . import _ops` inside the package.
    _install_ops_stub()
    try:
        import sglang_tnd

        result_queue.put(("ok", sglang_tnd.is_installed()))
    except BaseException as exc:  # report, don't die silently
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


class SglangTndSpawnArmingTest(unittest.TestCase):
    """Spawned-worker contract behind the ``tnd_sglang_accel.pth`` hook.

    ``sglang.launch_server`` spawns the Scheduler / TokenizerManager /
    detokenizer in fresh interpreters via ``multiprocessing`` (spawn). The
    children inherit ``TND_SGLANG_ACCEL`` but NOT the parent launcher's
    monkeypatch, so the .pth hook re-arms the patch at every interpreter
    startup. These tests spawn real child interpreters and exercise that exact
    code path; a mocked ``_ops`` stands in for the .so we cannot ship.
    """

    def _run_child(self, set_env):
        # A polluted parent env would leak TND_SGLANG_ACCEL into the child and
        # fire any really-installed .pth before the child's mocks are in place.
        saved = os.environ.pop("TND_SGLANG_ACCEL", None)
        ctx = multiprocessing.get_context("spawn")
        result_queue = ctx.Queue()
        proc = ctx.Process(
            target=_spawn_child_check, args=(_PKG, set_env, result_queue)
        )
        try:
            proc.start()
            try:
                status, payload = result_queue.get(timeout=120)
            except queue_mod.Empty:
                self.fail("spawned child produced no result within 120s")
        finally:
            proc.join(timeout=120)
            if proc.is_alive():
                proc.terminate()
                proc.join()
            if saved is not None:
                os.environ["TND_SGLANG_ACCEL"] = saved
        self.assertEqual(
            proc.exitcode, 0, f"spawned child exited {proc.exitcode}: {payload}"
        )
        self.assertEqual(
            status, "ok", f"child raised during import/install: {payload}"
        )
        return payload

    def test_spawned_child_arms_when_env_set(self):
        """A spawned worker with TND_SGLANG_ACCEL=1 must install on import."""
        self.assertTrue(
            self._run_child(set_env=True),
            "spawned child did not arm the patch: the .pth hook contract is "
            "broken and the engagement gate would demote the sglang_accel arm",
        )

    def test_spawned_child_stays_stock_when_env_unset(self):
        """No env flag -> no install: the stock `sglang` control arm is safe."""
        self.assertFalse(
            self._run_child(set_env=False),
            "spawned child armed the patch WITHOUT TND_SGLANG_ACCEL: the hook "
            "would contaminate the stock control arm",
        )


class _StubbedPackageTest(unittest.TestCase):
    """Import ``sglang_tnd`` against a stubbed torch/sglang/_ops, then restore."""

    CAPABILITY = None

    @classmethod
    def setUpClass(cls):
        cls._saved_mods = {
            k: sys.modules.get(k)
            for k in ("torch", "torch.nn", "sglang_tnd", "sglang_tnd._ops", "sglang_tnd.patch")
        }
        cls.torch = _install_torch_stub(cls.CAPABILITY)
        if _PKG not in sys.path:
            sys.path.insert(0, _PKG)
        _install_ops_stub(cls.CAPABILITY)
        sys.modules.pop("sglang_tnd", None)
        sys.modules.pop("sglang_tnd.patch", None)
        os.environ.pop("TND_SGLANG_ACCEL", None)
        os.environ.pop("TND_SGLANG_ALLOW_SM90PLUS", None)
        import sglang_tnd  # noqa: E402

        cls.sglang_tnd = sglang_tnd
        cls.patch = sglang_tnd.patch

    @classmethod
    def tearDownClass(cls):
        for k, v in cls._saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class SglangTndSm90RefusalTest(_StubbedPackageTest):
    """The INT8 wedge must not arm on Hopper/Blackwell.

    Measured on Qwen2.5-14B-Instruct fp16, conc=256, 600 requests, both sglang
    arms same-box on vm-a (runs 30893681087 / 30890799909):

        H100  gen tok/s -2.4%,  TTFT p50 +58.5%,  W/tok +3.1%
        B200  gen tok/s -5.1%,  ITL p50  +24.6%,  W/tok +16.6%

    The swapped kernel is ``cutlass::arch::Sm80`` and the CMake arch contract
    cannot express ``90a``/``100a``, so there is no WGMMA or tcgen05 cubin in any
    shipped artifact -- on SM90+ it races cuBLAS fp16 on native tensor cores.
    """

    CAPABILITY = (8, 0)  # class-level import happens on a benign device

    def _refuses(self, capability, override=None):
        saved_cuda = getattr(self.torch, "cuda", None)
        self.torch.cuda = types.SimpleNamespace(
            is_available=lambda: capability is not None,
            get_device_capability=lambda *a, **k: capability,
        )
        if override is not None:
            os.environ["TND_SGLANG_ALLOW_SM90PLUS"] = override
        else:
            os.environ.pop("TND_SGLANG_ALLOW_SM90PLUS", None)
        try:
            self.sglang_tnd._refuse_sm90_plus()
            return False
        except RuntimeError:
            return True
        finally:
            os.environ.pop("TND_SGLANG_ALLOW_SM90PLUS", None)
            if saved_cuda is None:
                delattr(self.torch, "cuda")
            else:
                self.torch.cuda = saved_cuda

    def test_arms_on_ampere(self):
        """A100 is where this kernel is native and measured +20.5-23.7%."""
        self.assertFalse(self._refuses((8, 0)))

    def test_arms_on_ada(self):
        self.assertFalse(self._refuses((8, 9)))

    def test_refuses_on_hopper(self):
        self.assertTrue(
            self._refuses((9, 0)),
            "sm_90 must refuse: the Sm80 INT8 kernel measured -2.4% gen tok/s and "
            "+3.1% W/tok vs stock sglang on H100 (run 30893681087)",
        )

    def test_refuses_on_blackwell(self):
        self.assertTrue(
            self._refuses((10, 0)),
            "sm_100 must refuse: -5.1% gen tok/s and +16.6% W/tok vs stock sglang "
            "on B200 (run 30890799909)",
        )

    def test_override_arms_on_hopper(self):
        """The SM90 FP8 bring-up needs a way back in."""
        self.assertFalse(self._refuses((9, 0), override="1"))

    def test_no_cuda_does_not_refuse(self):
        """CPU hosts must stay importable; the op probes make the real call."""
        self.assertFalse(self._refuses(None))


class SglangTndTensorParallelTest(_StubbedPackageTest):
    """The wedge is TP-SAFE and must wrap at TP>1, not refuse it.

    It used to replace ``LinearBase.forward`` wholesale, which dropped
    ``tensor_model_parallel_all_reduce`` on RowParallel projections — a wrong
    answer, not a slow one — so it refused TP>1 outright. It now substitutes
    only the matmul inside ``quant_method.apply``, leaving every collective in
    SGLang's hands, so TP>1 is correct by construction.

    That refusal was the binding blocker for the models this harness actually
    dispatches: GLM-5.x plans at TP=8, Qwen2.5-32B and Mixtral-8x7B at TP=2,
    Qwen2.5-72B at TP=4. Under the old code every one of those arms wrapped
    zero modules and was voided by the engagement gate.
    """

    CAPABILITY = (8, 0)

    def _model(self, tp_down=1, tp_gate=1):
        nn_module = sys.modules["torch.nn"].Module

        class FakeLinear(nn_module):
            def __init__(self, tp):
                self.weight = object()
                self.tp_size = tp

        down, gate = FakeLinear(tp_down), FakeLinear(tp_gate)

        class FakeModel(nn_module):
            def named_modules(self):
                return [("model.layers.0.mlp.down_proj", down),
                        ("model.layers.0.mlp.gate_up_proj", gate)]

        return FakeModel()

    def _apply(self, world_tp, tp_down=1, tp_gate=1):
        p = self.patch
        p._PATCH_APPLIED = False
        p._TP_REFUSED = 0
        saved = (p._global_tp_size, p._is_wrappable, p._wrap_linear)
        p._global_tp_size = lambda: world_tp
        p._is_wrappable = lambda mod: True
        # Signature mirrors the real _wrap_linear(mod, role, mode): the placement
        # table decides which roles are armed and resolve_mode decides which
        # kernel, and both are passed in. A 1-arg stub would silently pass here
        # while the real call site raised.
        p._wrap_linear = lambda mod, role=None, mode=None: True
        try:
            wrapped = p.apply_patch(self._model(tp_down, tp_gate))
            return wrapped, p.route_counters()["tp_refused"]
        finally:
            p._global_tp_size, p._is_wrappable, p._wrap_linear = saved
            p._PATCH_APPLIED = False
            p._TP_REFUSED = 0

    def test_wraps_at_tp1(self):
        self.assertEqual(self._apply(world_tp=1), (2, 0))

    def test_wraps_at_tp_gt_1(self):
        wrapped, refused = self._apply(world_tp=8)
        self.assertEqual(
            (wrapped, refused),
            (2, 0),
            "a TP=8 world must now wrap every eligible projection: the matmul "
            "seam leaves SGLang's all-reduce in place, so refusing here would "
            "void every GLM-5.x / Mixtral / 32B+ arm for no correctness gain",
        )

    def test_wraps_sharded_modules_when_world_probe_unavailable(self):
        """The per-module tp_size is no longer a refusal reason either."""
        self.assertEqual(self._apply(world_tp=0, tp_down=2, tp_gate=2), (2, 0))

    def test_sharded_and_unsharded_modules_both_wrap(self):
        self.assertEqual(self._apply(world_tp=0, tp_down=2, tp_gate=1), (2, 0))

    def test_tp_refused_counter_is_retired_but_still_reported(self):
        # Kept at 0 for wire compatibility: bench-merge-counters.py and stored
        # result JSON from older runs both read the key.
        self.assertIn("tp_refused", self.patch.route_counters())
        self.assertEqual(self._apply(world_tp=8)[1], 0)


class SglangTndQuantMethodSeamTest(_StubbedPackageTest):
    """The wrap must replace the MATMUL, never the forward.

    This is the whole TP-safety argument in one assertion: SGLang computes
    every linear through `self.quant_method.apply(self, x, bias=...)` and does
    the collectives around it. Replacing `forward` performs only the matmul and
    silently drops them.
    """

    CAPABILITY = (8, 0)

    def test_shim_delegates_unknown_attributes(self):
        shim_cls = self.patch._TndQuantMethodShim

        class Inner:
            marker = "inner"

            def apply(self, layer, x, bias=None):
                return ("stock", x, bias)

            def process_weights_after_loading(self, layer):
                return "processed"

        inner = Inner()
        shim = shim_cls(inner, lambda layer, x, bias, i: ("tnd", x, bias))
        # Everything SGLang may call on a LinearMethodBase keeps working.
        self.assertEqual(shim.marker, "inner")
        self.assertEqual(shim.process_weights_after_loading(None), "processed")
        # Only apply is ours.
        self.assertEqual(shim.apply(None, "X", bias="B"), ("tnd", "X", "B"))

    def test_shim_passes_the_bias_sglang_supplied(self):
        # At this seam SGLang has already resolved skip_bias_add into the bias
        # argument (None when the caller adds it after the all-reduce). The
        # wedge must honour that, not recompute it.
        shim_cls = self.patch._TndQuantMethodShim
        seen = {}

        def gemm(layer, x, bias, inner):
            seen["bias"] = bias
            return "out"

        shim = shim_cls(object(), gemm)
        shim.apply(None, "X", bias=None)
        self.assertIsNone(seen["bias"])
        shim.apply(None, "X", bias="B")
        self.assertEqual(seen["bias"], "B")

    def test_source_installs_on_quant_method_not_forward(self):
        src = (Path(__file__).resolve().parents[1] / "integrations"
               / "sglang-tnd" / "sglang_tnd" / "patch.py").read_text()
        self.assertIn("mod.quant_method = _TndQuantMethodShim(", src)
        self.assertNotIn("mod.forward = _fwd", src)


class SglangTndBlockFp8Test(_StubbedPackageTest):
    """A checkpoint that ARRIVES block-quantized is served in place.

    Before 2026-08-13 `_is_wrappable` required fp16/bf16, so on GLM-5.2-FP8 /
    DeepSeek-V3-FP8 the linear wedge wrapped ZERO modules — every MLA
    projection ran stock while the arm reported itself accelerated only if the
    MoE wedge happened to engage. The e4m3 + fp32 [N/128, K/128]
    `weight_scale_inv` bundle (sglang v0.5.17 Fp8LinearMethod, un-transposed,
    no input_scale on the block path) now routes to the dense W8A16 kernel.
    """

    CAPABILITY = (9, 0)

    def _T(self, shape, dtype, cuda=True):
        """A tensor-shaped stub that passes `isinstance(w, torch.Tensor)` —
        `_is_wrappable` checks that, so a plain object would be rejected for
        the wrong reason and the test would pass vacuously."""
        t = self.torch.Tensor()
        t.shape = shape
        t.dtype = dtype
        t.is_cuda = cuda
        t.data = t
        t.dim = lambda: len(shape)
        return t

    def _mod(self, wdtype="float8_e4m3fn", scale_shape=(2, 4),
             scale_dtype="float32", with_scale=True):
        m = types.SimpleNamespace()
        m.weight = self._T((256, 512), wdtype)
        if with_scale:
            m.weight_scale_inv = self._T(scale_shape, scale_dtype)
        return m

    def _stub_kernel(self, eligible=True, reason="nope"):
        """Stub tnd.kernels.fp8_linear_triton — the real one needs triton."""
        mod = types.ModuleType("tnd.kernels.fp8_linear_triton")
        mod.blockfp8_linear_eligible = lambda w, s: (
            (True, "eligible") if eligible and s is not None
            else (False, reason))
        mod.blockfp8_linear = lambda x, w, s, b=None: "BLOCKFP8-OUT"
        saved = {k: sys.modules.get(k)
                 for k in ("tnd", "tnd.kernels", "tnd.kernels.fp8_linear_triton")}
        for name in ("tnd", "tnd.kernels"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["tnd.kernels.fp8_linear_triton"] = mod
        self.addCleanup(lambda: [sys.modules.pop(k, None) if v is None
                                 else sys.modules.__setitem__(k, v)
                                 for k, v in saved.items()])
        return mod

    def test_block_fp8_bundle_is_recognized(self):
        self._stub_kernel()
        self.assertIsNotNone(self.patch._blockfp8_bundle(self._mod()))

    def test_missing_scale_is_not_a_bundle(self):
        self._stub_kernel()
        self.assertIsNone(
            self.patch._blockfp8_bundle(self._mod(with_scale=False)))

    def test_bf16_weight_is_not_a_block_bundle(self):
        # The bf16 path must keep going to the quantize-at-load wrappers.
        self._stub_kernel()
        self.assertIsNone(self.patch._blockfp8_bundle(self._mod(wdtype="bf16")))

    def test_ineligible_bundle_skips_by_name_once(self):
        self._stub_kernel(eligible=False, reason="ue8m0 grid")
        self.patch._BLOCKFP8_SKIPS.clear()
        self.assertIsNone(self.patch._blockfp8_bundle(self._mod()))
        self.assertIn("ue8m0 grid", "".join(self.patch._BLOCKFP8_SKIPS))

    def test_wrap_routes_block_fp8_before_the_mode_wrappers(self):
        # A block-quantized weight has ONE servable route regardless of the
        # requested int8/fp8 mode: re-quantizing it would mean dequantizing
        # first — more error and more work than using what shipped.
        src = (Path(__file__).resolve().parents[1] / "integrations"
               / "sglang-tnd" / "sglang_tnd" / "patch.py").read_text()
        body = src.split("def _wrap_linear(", 1)[1].split("def _wrap_linear_int8", 1)[0]
        i_block = body.index("_blockfp8_bundle(mod)")
        i_mode = body.index('if mode == "fp8"')
        self.assertLess(i_block, i_mode,
                        "block-FP8 must be decided before the mode wrappers")

    def test_is_wrappable_accepts_the_block_fp8_module(self):
        # The mutation that matters: reverting `_is_wrappable` to fp16/bf16
        # only. Nothing else in this file would notice, and on GLM-5.2-FP8
        # that reversion means the wedge silently wraps zero linears again.
        self._stub_kernel()
        linear_mod = types.ModuleType("sglang.srt.layers.linear")

        class LinearBase:
            pass

        linear_mod.LinearBase = LinearBase
        saved = {k: sys.modules.get(k) for k in
                 ("sglang", "sglang.srt", "sglang.srt.layers",
                  "sglang.srt.layers.linear")}
        for name in ("sglang", "sglang.srt", "sglang.srt.layers"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["sglang.srt.layers.linear"] = linear_mod
        self.addCleanup(lambda: [sys.modules.pop(k, None) if v is None
                                 else sys.modules.__setitem__(k, v)
                                 for k, v in saved.items()])

        class Mod(LinearBase):
            pass

        m = Mod()
        m.weight = self._T((256, 512), "float8_e4m3fn")
        m.weight_scale_inv = self._T((2, 4), "float32")
        self.assertTrue(self.patch._is_wrappable(m),
                        "a block-quantized linear must be wrappable")
        # bf16 still wrappable (the pre-existing path is untouched)...
        m2 = Mod()
        m2.weight = self._T((256, 512), "bfloat16")
        self.assertTrue(self.patch._is_wrappable(m2))
        # ...and an INT8 weight is still refused.
        m3 = Mod()
        m3.weight = self._T((256, 512), "int8")
        self.assertFalse(self.patch._is_wrappable(m3))

    def _nvfp4_mod(self, scale_shape=(256, 32), s2_numel=1):
        m = types.SimpleNamespace()
        m.weight = self._T((256, 256), "uint8")     # [N, K/2] -> K = 512
        m.weight_scale = self._T(scale_shape, "float8_e4m3fn")
        s2 = self._T((s2_numel,), "float32")
        s2.numel = lambda: s2_numel
        m.weight_scale_2 = s2
        return m

    def _stub_nvfp4(self, eligible=True, reason="swizzled"):
        mod = sys.modules.get("tnd.kernels.fp8_linear_triton")
        if mod is None:
            mod = self._stub_kernel()
        mod.nvfp4_linear_eligible = lambda w, s, g: (
            (True, "eligible") if eligible and s is not None and g is not None
            else (False, reason))
        mod.nvfp4_linear = lambda x, w, s, g, b=None: "NVFP4-OUT"
        return mod

    def test_plain_nvfp4_bundle_is_recognized(self):
        self._stub_kernel()
        self._stub_nvfp4()
        self.assertIsNotNone(self.patch._nvfp4_bundle(self._nvfp4_mod()))

    def test_swizzled_nvfp4_is_refused_by_name(self):
        # sglang's NVFP4 LINEAR path permutes its scale grid into
        # weight_scale_interleaved. Inverting that is follow-up work needing
        # the verbatim upstream source; guessing it would be silently wrong
        # arithmetic, so the wedge must refuse and say why.
        self._stub_kernel()
        self._stub_nvfp4(eligible=False, reason="not the plain grid (swizzled)")
        self.patch._BLOCKFP8_SKIPS.clear()
        self.assertIsNone(self.patch._nvfp4_bundle(self._nvfp4_mod()))
        joined = "".join(self.patch._BLOCKFP8_SKIPS)
        self.assertIn("swizzled", joined)
        self.assertIn("NVFP4 linear", joined)

    def test_nvfp4_is_wrappable_and_routes_before_the_mode_branch(self):
        self._stub_kernel()
        self._stub_nvfp4()
        linear_mod = types.ModuleType("sglang.srt.layers.linear")

        class LinearBase:
            pass

        linear_mod.LinearBase = LinearBase
        saved = {k: sys.modules.get(k) for k in
                 ("sglang", "sglang.srt", "sglang.srt.layers",
                  "sglang.srt.layers.linear")}
        for name in ("sglang", "sglang.srt", "sglang.srt.layers"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["sglang.srt.layers.linear"] = linear_mod
        self.addCleanup(lambda: [sys.modules.pop(k, None) if v is None
                                 else sys.modules.__setitem__(k, v)
                                 for k, v in saved.items()])

        class Mod(LinearBase):
            pass

        m = Mod()
        nv = self._nvfp4_mod()
        m.weight, m.weight_scale, m.weight_scale_2 = (
            nv.weight, nv.weight_scale, nv.weight_scale_2)
        self.assertTrue(self.patch._is_wrappable(m))

        src = (Path(__file__).resolve().parents[1] / "integrations"
               / "sglang-tnd" / "sglang_tnd" / "patch.py").read_text()
        body = src.split("def _wrap_linear(", 1)[1].split("def _wrap_linear_blockfp8", 1)[0]
        self.assertLess(body.index("_nvfp4_bundle(mod)"),
                        body.index('if mode == "fp8"'),
                        "NVFP4 must be decided before the mode wrappers")

    def test_nvfp4_marker_is_its_own(self):
        src = (Path(__file__).resolve().parents[1] / "integrations"
               / "sglang-tnd" / "sglang_tnd" / "patch.py").read_text()
        self.assertIn("nvfp4_w4a16_linear LIVE [TND-ROUTE]", src)
        block = (src.split("def _wrap_linear_nvfp4", 1)[1]
                    .split("def _wrap_linear_int8", 1)[0])
        for other in ("fp8_w8a8_linear LIVE", "blockfp8_w8a16_linear LIVE"):
            self.assertNotIn(other, block)

    def test_engagement_marker_names_the_kernel_that_ran(self):
        src = (Path(__file__).resolve().parents[1] / "integrations"
               / "sglang-tnd" / "sglang_tnd" / "patch.py").read_text()
        self.assertIn("blockfp8_w8a16_linear LIVE [TND-ROUTE]", src)
        # It must NOT claim the W8A8 marker: different kernel, different
        # numerics, and the parity gate distinguishes them.
        block = (src.split("def _wrap_linear_blockfp8", 1)[1]
                    .split("def _wrap_linear_int8", 1)[0])
        self.assertNotIn("fp8_w8a8_linear LIVE", block)
class _FakeActivation:
    """Minimal stand-in for the activation tensor ``_apply`` measures M from."""

    shape = (16, 8192)

    def numel(self):
        return 16 * 8192


class SglangTndFp8FallbackTest(_StubbedPackageTest):
    """A throwing FP8 GEMM must degrade to stock, not raise out of the forward.

    The handler used to read ``_orig(x, *args, **kwargs)`` — three names that
    stopped existing when the wedge moved from replacing ``forward`` to
    overriding ``quant_method.apply``. The INT8 twin was migrated in the same
    change; this one was not.

    Nothing caught it because the only way to reach the line is to make the FP8
    kernel throw, and that is precisely what the ``torch.cuda.synchronize()``
    directly above it exists to provoke: a custom FP8 GEMM that fails to launch
    poisons the CUDA context, and the sync converts the async fault into a
    catchable exception. So the one path the fallback exists for was the one
    path that raised ``NameError`` instead of falling back.

    These tests drive the installed shim rather than reading patch.py, because a
    source-text assertion would have passed against the broken code.
    """

    CAPABILITY = (9, 0)
    _ABSENT = object()

    def setUp(self):
        p = self.patch
        self._saved_cuda = getattr(self.torch, "cuda", None)
        self.torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda *a, **k: (9, 0),
            synchronize=lambda *a, **k: None,
        )
        # The shared _ops stub does not define tnd_ops at all (only the real
        # module does), so absence has to round-trip as absence.
        self._saved_ops = {
            name: getattr(p._ops, name, self._ABSENT)
            for name in ("tnd_ops", "select_fp8_gemm")
        }
        self._saved = (p._m_eligible, p._shape_eligible)
        # The stock fallback IS the subject of this class, and a module whose
        # source weight has been released has no stock path by construction
        # (`inner.apply` reads `layer.weight`). So this harness pins the
        # UNRELEASED configuration -- which is what it always tested, back when
        # that was the only one. The released half lives in
        # tests/test_sglang_tnd_weight_release.py.
        self._saved_release = p._RELEASE_WEIGHTS
        p._RELEASE_WEIGHTS = False
        p._ops.tnd_ops = lambda: types.SimpleNamespace(
            fp8_quantize_rows=lambda w: (
                types.SimpleNamespace(shape=(4096, 8192)), "scale"),
        )
        # Eligibility is not the subject: force both gates open so the only
        # branch under test is the exception handler.
        p._m_eligible = lambda m: True
        p._shape_eligible = lambda n, k: True
        self._reset_counters()

    def tearDown(self):
        p = self.patch
        for name, value in self._saved_ops.items():
            if value is self._ABSENT:
                delattr(p._ops, name)
            else:
                setattr(p._ops, name, value)
        p._m_eligible, p._shape_eligible = self._saved
        p._RELEASE_WEIGHTS = self._saved_release
        if self._saved_cuda is None:
            del self.torch.cuda
        else:
            self.torch.cuda = self._saved_cuda
        self._reset_counters()

    def _reset_counters(self):
        self.patch._ROUTE_QUANT = 0
        self.patch._ROUTE_STOCK = 0
        self.patch._ROUTE_LOGGED = False

    def _wrap(self, gemm):
        """Really run ``_wrap_linear_fp8``, then return the patched module."""
        p = self.patch
        p._ops.select_fp8_gemm = lambda: (gemm, "sm90")
        nn_module = sys.modules["torch.nn"].Module

        class Inner:
            def apply(self, layer, x, bias=None):
                return ("stock", bias)

        class FakeLinear(nn_module):
            def __init__(self):
                self.weight = types.SimpleNamespace(data=object())
                self.quant_method = Inner()

        mod = FakeLinear()
        self.assertTrue(
            p._wrap_linear_fp8(mod),
            "the wedge must install before its fallback can be exercised",
        )
        return mod

    def test_a_throwing_gemm_returns_the_stock_result(self):
        def boom(*a, **k):
            raise RuntimeError("no kernel image is available for execution")

        mod = self._wrap(boom)
        # The bug raised NameError here.
        self.assertEqual(
            mod.quant_method.apply(None, _FakeActivation(), bias="B"),
            ("stock", "B"),
        )

    def test_a_deferred_fault_from_the_sync_also_falls_back(self):
        """The documented H100 shape: the launch succeeds, the sync reports it."""
        self.torch.cuda.synchronize = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("CUDA error: no kernel image is available")
        )
        mod = self._wrap(lambda *a, **k: "unreachable-output")
        self.assertEqual(
            mod.quant_method.apply(None, _FakeActivation(), bias=None),
            ("stock", None),
        )

    def test_the_fallback_counts_as_stock_not_as_quant(self):
        """An arm that fell back must not be able to claim acceleration."""
        def boom(*a, **k):
            raise RuntimeError("kernel rejected")

        mod = self._wrap(boom)
        mod.quant_method.apply(None, _FakeActivation(), bias=None)
        counters = self.patch.route_counters()
        self.assertEqual(counters["stock"], 1)
        self.assertEqual(
            counters["quant"], 0,
            "counting a failed GEMM as quant would let bench-merge-counters.py "
            "report a fallback run as engaged",
        )

    def test_a_working_gemm_still_routes_to_the_kernel(self):
        """Guard the guard: the fallback must not swallow the success path."""
        mod = self._wrap(lambda *a, **k: "tnd-output")
        self.assertEqual(
            mod.quant_method.apply(None, _FakeActivation(), bias=None),
            "tnd-output",
        )
        self.assertEqual(self.patch.route_counters()["quant"], 1)


class SglangTndSm100PlacementTest(_StubbedPackageTest):
    """Blackwell (sm_100) placement: FP8 on ALL FOUR projection roles.

    The sm_100 rows no longer mirror Hopper's split. They used to, because the
    arch-agnostic cuBLASLt path was all Blackwell had and Hopper's numbers were
    the only ones available. Blackwell now runs `fp8_w8a8_linear_sm100`
    (sm_100f, tcgen05), and measured on 1xB200 (Qwen2.5-7B bf16, conc 32,
    200 req, n=5) arming the down-projections too is the better configuration:
    2149 gen tok/s / W/tok 0.2606 at 56/56 armed, against 2141 / 0.2642 at
    28/56, against stock sglang's 2067 / 0.2777.

    Hopper's down_proj loss was a fact about the sm_90 kernel, not about
    down_proj.
    """

    def setUp(self):
        # resolve_mode consults TND_SGLANG_FP8_WEIGHTS before the table; clear
        # it so the test exercises the placement-table path, not the flag.
        os.environ.pop("TND_SGLANG_FP8_WEIGHTS", None)
        os.environ.pop("TND_SGLANG_ALLOW_SM90PLUS", None)

    def test_sm100_placement_arms_fp8_on_gate_up(self):
        # Blackwell (sm_100) arms FP8 on gate_up_proj and dense_h_to_4h.
        self.assertEqual(self.patch._placement_for_role("gate_up_proj", 100), "fp8")
        self.assertEqual(self.patch._placement_for_role("dense_h_to_4h", 100), "fp8")

    def test_sm100_placement_arms_the_down_projections_too(self):
        # Measured on B200, not inherited from Hopper: see the class docstring.
        # sm_90 is deliberately NOT changed -- that split is still the Hopper
        # measurement, and the assertion below is what keeps the two apart.
        self.assertEqual(self.patch._placement_for_role("down_proj", 100), "fp8")
        self.assertEqual(self.patch._placement_for_role("dense_4h_to_h", 100), "fp8")
        self.assertEqual(self.patch._placement_for_role("down_proj", 90), "stock")

    def test_sm100_resolve_mode_returns_fp8(self):
        # On sm_100, resolve_mode returns "fp8" because the placement table
        # arms FP8 on some roles.
        self.assertEqual(self.patch.resolve_mode(100), "fp8")


class SglangTndMoeScaleSnapshotTest(_StubbedPackageTest):
    """The pre-rewrite fp32 scale-grid snapshot for Blackwell MoE layers.

    On sm_100, SGLang's DeepGEMM ``process_weights_after_loading`` rewrites the
    checkpoint's fp32 ``[E, N/128, K/128]`` scale grids to compressed ue8m0
    (uint8). ``_snapshot_moe_fp8_scales`` stashes the original fp32 grids
    BEFORE that rewrite so the TND MoE path can use them. When the scales are
    already uint8 (post-rewrite), the snapshot is skipped.
    """

    def test_snapshot_moe_fp8_scales_captures_fp32(self):
        # The snapshot function should capture fp32 scales and clone them.
        class _FakeScale:
            def __init__(self, dtype_str="fp32"):
                self.dtype = dtype_str

            def clone(self):
                return self

        class _FakeMoELayer:
            def __init__(self, scale_dtype="fp32"):
                self.w13_weight = _FakeScale("fp8_e4m3fn")
                self.w2_weight = _FakeScale("fp8_e4m3fn")
                self.w13_weight_scale_inv = _FakeScale(scale_dtype)
                self.w2_weight_scale_inv = _FakeScale(scale_dtype)

            def named_modules(self):
                yield "moe", self

        # Patch torch for the snapshot function
        _orig_torch = sys.modules.get("torch")
        torch_stub = types.ModuleType("torch")
        torch_stub.float32 = "fp32"
        torch_stub.uint8 = "uint8"
        sys.modules["torch"] = torch_stub
        try:
            model = _FakeMoELayer("fp32")
            count = self.patch._snapshot_moe_fp8_scales(model)
            self.assertEqual(count, 1)
            self.assertTrue(hasattr(model, "_tnd_fp8_scale_snapshot"))
        finally:
            if _orig_torch is not None:
                sys.modules["torch"] = _orig_torch
            else:
                sys.modules.pop("torch", None)

    def test_snapshot_skips_uint8_scales(self):
        # When scales are already uint8 (post-rewrite), snapshot is skipped.
        class _FakeScale:
            def __init__(self, dtype_str="fp32"):
                self.dtype = dtype_str

            def clone(self):
                return self

        class _FakeMoELayer:
            def __init__(self, scale_dtype="fp32"):
                self.w13_weight = _FakeScale("fp8_e4m3fn")
                self.w2_weight = _FakeScale("fp8_e4m3fn")
                self.w13_weight_scale_inv = _FakeScale(scale_dtype)
                self.w2_weight_scale_inv = _FakeScale(scale_dtype)

            def named_modules(self):
                yield "moe", self

        _orig_torch = sys.modules.get("torch")
        torch_stub = types.ModuleType("torch")
        torch_stub.float32 = "fp32"
        torch_stub.uint8 = "uint8"
        sys.modules["torch"] = torch_stub
        try:
            model = _FakeMoELayer("uint8")
            count = self.patch._snapshot_moe_fp8_scales(model)
            self.assertEqual(count, 0)
            self.assertFalse(hasattr(model, "_tnd_fp8_scale_snapshot"))
        finally:
            if _orig_torch is not None:
                sys.modules["torch"] = _orig_torch
            else:
                sys.modules.pop("torch", None)



class SglangTndMlaProjectionTest(_StubbedPackageTest):
    """TND_SGLANG_MLA_PROJECTIONS: the MLA wrap set and its placement rows.

    The default wrapped set is what makes this arm comparable to the vLLM
    datum (see patch.py), so the flag OFF must leave it byte-identical. The
    flag ON adds five attention projections -- and every one of them needs a
    `_PLACEMENT_TABLE` row, because an unknown role answers "int8" and trips
    `_refuse_sm90_plus()` on Hopper/Blackwell. These rows are UNMEASURED and
    reachable only behind the default-OFF flag.
    """

    def test_default_proj_names_unchanged_when_mla_flag_off(self):
        self.assertEqual(
            self.patch._PROJ_NAMES, self.patch._DEFAULT_PROJ_NAMES,
            "flag off must leave the wrapped set byte-identical to the vLLM datum",
        )

    def test_mla_flag_adds_mla_projections(self):
        self._reload_patch({"TND_SGLANG_MLA_PROJECTIONS": "1"})
        names = self.patch._PROJ_NAMES
        for role in self.patch._MLA_PROJ_NAMES:
            self.assertIn(role, names)
        # Defaults still first: the two vLLM-datum names lead the tuple.
        self.assertEqual(
            names[: len(self.patch._DEFAULT_PROJ_NAMES)],
            self.patch._DEFAULT_PROJ_NAMES,
        )

    def test_mla_roles_have_placement_entries(self):
        for cap in (90, 100):
            for role in self.patch._MLA_PROJ_NAMES:
                placement = self.patch._placement_for_role(role, cap)
                self.assertNotEqual(
                    placement, "int8",
                    f"{role} at sm_{cap} must not fall through to int8: that "
                    "placement trips _refuse_sm90_plus() and aborts arming",
                )
                self.assertIn(placement, ("fp8", "stock"))
        for role in self.patch._MLA_PROJ_NAMES:
            self.assertEqual(
                self.patch._placement_for_role(role, 80), "stock",
                "sm_80 has no measurement for any MLA role; stock is the "
                "honest default",
            )

    def test_operator_proj_names_env_still_wins(self):
        self._reload_patch({
            "TND_SGLANG_PROJ_NAMES": "foo,bar",
            "TND_SGLANG_MLA_PROJECTIONS": "1",
        })

    def _reload_patch(self, env):
        """Reload the patch module with `env` set, then restore the old env.

        The reload must happen WHILE the env is set (the module reads the env
        at import); the restore happens after the reload returns. The finally
        branch restores even if the reload itself raised, so a failing test
        cannot poison later files with TND_SGLANG_* leaks -- the same class of
        collection-order defect INV-a-snapshot-at-import-is-stale-by-teardown
        paid for.
        """
        saved = {k: os.environ.pop(k, None) for k in env}
        try:
            os.environ.update(env)
            importlib.reload(self.patch)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class SglangTndCompileGuardTest(_StubbedPackageTest):
    """Counter mutation is bookkeeping, not dispatch: skipped under Dynamo.

    A module-global STORE is untraceable by Dynamo (graph break gb0059, the
    vLLM twin's precedent). The guards must suppress ONLY the bookkeeping;
    the kernel dispatch and its return value are untouched.
    """

    CAPABILITY = (8, 9)


    _ABSENT = object()

    def setUp(self):
        p = self.patch
        self._saved_cuda = getattr(self.torch, "cuda", None)
        self.torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda *a, **k: self.CAPABILITY,
            synchronize=lambda *a, **k: None,
        )
        self._saved_ops = {
            name: getattr(p._ops, name, self._ABSENT)
            for name in ("tnd_ops",)
        }
        self._saved = (p._m_eligible, p._shape_eligible,
                       p._RELEASE_WEIGHTS, p._memory_saver_active)
        # Gates are not the subject; force the kernel route.
        p._shape_eligible = lambda n, k: True
        p._m_eligible = lambda m: True
        p._memory_saver_active = lambda: False
        p._ROUTE_QUANT = 0
        p._ROUTE_STOCK = 0
        p._ROUTE_LOGGED = False

    def tearDown(self):
        p = self.patch
        for name, value in self._saved_ops.items():
            if value is self._ABSENT:
                if hasattr(p._ops, name):
                    delattr(p._ops, name)
            else:
                setattr(p._ops, name, value)
        (p._m_eligible, p._shape_eligible, p._RELEASE_WEIGHTS,
         p._memory_saver_active) = self._saved
        if self._saved_cuda is None:
            if hasattr(self.torch, "cuda"):
                del self.torch.cuda
        else:
            self.torch.cuda = self._saved_cuda
        p._ROUTE_QUANT = 0
        p._ROUTE_STOCK = 0
        p._ROUTE_LOGGED = False

    def test_counter_increment_skipped_under_compile(self):
        p = self.patch
        p._ops.tnd_ops = lambda: types.SimpleNamespace(
            int8_quantize_rows=lambda w: (
                types.SimpleNamespace(shape=(4096, 8192)), "scale"),
            int8_w8a8_linear=lambda *a, **k: "tnd-output",
        )
        nn_module = sys.modules["torch.nn"].Module

        class Inner:
            def apply(self, layer, x, bias=None):
                return ("stock", bias)

        class FakeLinear(nn_module):
            def __init__(self):
                self.weight = types.SimpleNamespace(data=object())
                self.quant_method = Inner()

        mod = FakeLinear()
        self.assertTrue(p._wrap_linear_int8(mod))

        before = p.route_counters()
        original_guard = p._tnd_is_compiling
        p._tnd_is_compiling = lambda: True
        try:
            result = mod.quant_method.apply(mod, _FakeActivation(), None)
        finally:
            p._tnd_is_compiling = original_guard
        self.assertEqual(
            p.route_counters(), before,
            "a graph-captured call must leave every route counter alone",
        )
        self.assertEqual(result, "tnd-output")




if __name__ == "__main__":
    unittest.main()
