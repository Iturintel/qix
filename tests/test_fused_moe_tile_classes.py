"""Plan W6.4 -- the list of MoE tile classes the load warms (`moe_tile_classes`).

WHAT THIS PINS
--------------
`fused_experts` picks a tile config from the token count `M`, and Triton compiles one
kernel per config and per launch variant. A served step whose `M` reaches a variant no
load-time step ran compiles inside the step. `moe_tile_classes(E, N, K, top_k, m_max)`
lists the `M` values to run at load, and `GenerationModelRunner._warm_moe_tiles` runs
`fused_experts` once for each.

1. The default rule (no tuned table, E=128 as in Qwen3-30B-A3B on a B200): each distinct
   config appears once, every listed `M` maps back to its config, and the smallest `M`
   of each config comes first. `ran_ms` (the decode graph buckets) removes the variants
   those steps ran.
2. A tuned-table fixture (the table snaps `M` to its nearest key): the same, and the
   middle config lists one `M` for each launch variant a prompt step can reach: the
   fused aligner and the four-stage aligner, with `num_valid_tokens` a multiple of 16
   or not (Triton specialises an int argument on that).

Both run on a CPU: the module loads against a stub `triton`, as in
`tests/test_moe_grid_sizing.py`, and the planner reads host integers only.

    python -m unittest tests.test_fused_moe_tile_classes -v
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _module_stub_hygiene import refresh_pristine, stub_module  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PY_DIR = REPO / "python"
FMT_PATH = PY_DIR / "tnd" / "kernels" / "fused_moe_triton.py"
FP8_PATH = PY_DIR / "tnd" / "kernels" / "fp8_moe_quant.py"

_STUBBED_MODULES = ("triton", "triton.language", "tnd", "tnd.kernels",
                    "tnd.kernels.triton_kernels", "tnd.kernels.fp8_moe_quant")
_PRISTINE_MODULES = {k: sys.modules.get(k) for k in _STUBBED_MODULES}
_FMT = None


def _load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fmt():
    """`fused_moe_triton` loaded once against a stub `triton`; `sys.modules` restored."""
    global _FMT
    if _FMT is not None:
        return _FMT
    refresh_pristine(_PRISTINE_MODULES, _STUBBED_MODULES)
    triton_stub = stub_module("triton")
    triton_stub.jit = lambda fn: fn
    triton_stub.cdiv = lambda a, b: -(-a // b)
    triton_stub.next_power_of_2 = lambda n: 1 << (max(int(n) - 1, 0)).bit_length()
    triton_stub.__version__ = "0.0.0-stub"
    tl_stub = stub_module("triton.language")
    tl_stub.constexpr = object()
    tl_stub.float16 = "stub:tl.float16"
    tl_stub.bfloat16 = "stub:tl.bfloat16"
    triton_stub.language = tl_stub
    tnd_pkg = stub_module("tnd")
    tnd_pkg.__path__ = [str(PY_DIR / "tnd")]
    kernels_pkg = stub_module("tnd.kernels")
    kernels_pkg.__path__ = [str(PY_DIR / "tnd" / "kernels")]
    try:
        sys.modules.update({"triton": triton_stub, "triton.language": tl_stub,
                            "tnd": tnd_pkg, "tnd.kernels": kernels_pkg})
        sys.modules.pop("tnd.kernels.fp8_moe_quant", None)
        _load_by_path("tnd.kernels.fp8_moe_quant", FP8_PATH)
        _FMT = _load_by_path("tnd_fused_moe_triton_tile_classes_probe", FMT_PATH)
    finally:
        sys.modules.pop("tnd_fused_moe_triton_tile_classes_probe", None)
        for k in _STUBBED_MODULES:
            v = _PRISTINE_MODULES.get(k)
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return _FMT


def _key(cfg):
    return tuple(sorted(cfg.items()))


class MoeTileClassesTest(unittest.TestCase):
    E, N, K, TOP_K = 128, 768, 2048, 8

    def _assert_plan(self, fmt, classes, m_max):
        """Every config once; every listed M maps back; every M in range has a listed
        M with the same config and the same launch variant."""
        keys = [_key(c.config) for c in classes]
        self.assertEqual(len(keys), len(set(keys)), "a config is listed twice")
        reps = set()
        for c in classes:
            self.assertEqual(list(c.ms), sorted(c.ms))
            for m in c.ms:
                self.assertEqual(
                    fmt.get_default_config(m, self.E, self.N, self.K, self.TOP_K), c.config)
                reps.add((_key(c.config),
                          fmt._moe_launch_variant(m, self.E, self.TOP_K, c.config["BLOCK_SIZE_M"])))
        for m in range(1, m_max + 1):
            cfg = fmt.get_default_config(m, self.E, self.N, self.K, self.TOP_K)
            self.assertIn((_key(cfg), fmt._moe_launch_variant(
                m, self.E, self.TOP_K, cfg["BLOCK_SIZE_M"])), reps,
                f"M={m}: no listed M runs its config and launch variant")

    def test_default_rule_lists_each_config_once_with_an_m_that_maps_back(self):
        fmt = _fmt()
        m_max = 8192
        with mock.patch.object(fmt, "_device_name", lambda: None):
            classes = fmt.moe_tile_classes(self.E, self.N, self.K, self.TOP_K, m_max)
            self._assert_plan(fmt, classes, m_max)
            # The rule's thresholds (M 32, 64, 96, 128, 512) give six configs up to 8,192.
            self.assertEqual({_key(c.config) for c in classes},
                             {_key(fmt._default_rule_config(m, self.E))
                              for m in range(1, m_max + 1)})
            self.assertEqual([c.ms[0] for c in classes], [1, 33, 65, 97, 129, 513])
            # The decode graph buckets already ran their variants: those are left out.
            ran = (1, 2, 4, 8, 16, 32, 64, 128)
            left = fmt.moe_tile_classes(self.E, self.N, self.K, self.TOP_K, m_max, ran_ms=ran)
            self.assertEqual([_key(c.config) for c in left], [_key(c.config) for c in classes])
            self.assertLess(sum(len(c.ms) for c in left), sum(len(c.ms) for c in classes))
            left_variants = {(_key(c.config), fmt._moe_launch_variant(
                m, self.E, self.TOP_K, c.config["BLOCK_SIZE_M"])) for c in left for m in c.ms}
            for m in ran:
                cfg = fmt._default_rule_config(m, self.E)
                self.assertNotIn((_key(cfg), fmt._moe_launch_variant(
                    m, self.E, self.TOP_K, cfg["BLOCK_SIZE_M"])), left_variants)

    def test_tuned_table_lists_every_launch_variant_of_a_config(self):
        fmt = _fmt()
        cfg_a = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128,
                 "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4}
        cfg_b = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
                 "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}
        cfg_c = {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
                 "GROUP_SIZE_M": 1, "num_warps": 8, "num_stages": 3}
        table = {8: cfg_a, 64: cfg_b, 512: cfg_c}
        m_max = 300
        with mock.patch.object(fmt, "_device_name", lambda: "FAKE_GPU"), \
                mock.patch.object(fmt, "_resolve_tile_table", lambda E, N, dev, fp8: table):
            classes = fmt.moe_tile_classes(self.E, self.N, self.K, self.TOP_K, m_max)
            self._assert_plan(fmt, classes, m_max)
            # M snaps to the nearest key: 1..36 -> 8, 37..288 -> 64, 289.. -> 512.
            self.assertEqual([c.config for c in classes], [cfg_a, cfg_b, cfg_c])
            self.assertEqual([c.ms[0] for c in classes], [1, 37, 289])
            mid = classes[1]
            variants = [fmt._moe_launch_variant(m, self.E, self.TOP_K, 64) for m in mid.ms]
            # Both aligner arms, each with num_valid_tokens a multiple of 16 and not.
            self.assertEqual({v[0] for v in variants}, {"fused", "stages"})
            self.assertEqual({v[1] for v in variants}, {0, 16})
            self.assertEqual(len(mid.ms), 4)


if __name__ == "__main__":
    unittest.main()
