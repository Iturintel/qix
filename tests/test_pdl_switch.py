"""`tnd.kernels.pdl`: the ``TND_PDL`` switch and the safety rule of every opted-in kernel.

A kernel launched with programmatic dependent launch may start before the kernel before
it has finished. If it reads (or writes) memory before ``gdc_wait``, it races that
kernel: on a GPU a wrong value now and then, on a CPU nothing at all. So the rule is
checked here from the source text, without Triton: each kernel in `pdl.PDL_KERNELS`
takes ``PDL: tl.constexpr = False``, its first statement after the docstring is
``if PDL: gdc_wait()``, and every launch of it passes ``**_pdl.kw(...)``, which sets the
constexpr and the launch option together (phase P).
"""
from __future__ import annotations

import ast
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, ROOT)

from tnd.kernels import pdl  # noqa: E402


def _functions(path: str) -> tuple[ast.Module, dict]:
    with open(os.path.join(ROOT, path)) as fh:
        tree = ast.parse(fh.read())
    return tree, {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def _is_wait_first(fn: ast.FunctionDef) -> bool:
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        body = body[1:]                                   # the docstring
    if not body or not isinstance(body[0], ast.If):
        return False
    st = body[0]
    if not (isinstance(st.test, ast.Name) and st.test.id == "PDL") or st.orelse or len(st.body) != 1:
        return False
    call = st.body[0].value if isinstance(st.body[0], ast.Expr) else None
    return (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == "gdc_wait" and not call.args)


class PdlSafetyRuleTest(unittest.TestCase):
    def test_every_opted_in_kernel_waits_before_anything_else(self):
        for path, name in pdl.PDL_KERNELS:
            with self.subTest(kernel=name):
                _, fns = _functions(path)
                self.assertIn(name, fns, f"{name} is not in {path}")
                fn = fns[name]
                last = fn.args.args[-1]
                self.assertEqual("PDL", last.arg, f"{name}: PDL must be the last parameter")
                self.assertEqual("tl.constexpr", ast.unparse(last.annotation))
                self.assertIs(False, fn.args.defaults[-1].value, f"{name}: PDL must default to False")
                self.assertTrue(_is_wait_first(fn),
                                f"{name}: the first statement must be `if PDL: gdc_wait()`")

    def test_every_launch_of_an_opted_in_kernel_takes_the_paired_keywords(self):
        by_file: dict[str, set] = {}
        for path, name in pdl.PDL_KERNELS:
            by_file.setdefault(path, set()).add(name)
        for path, names in by_file.items():
            tree, _ = _functions(path)
            seen = set()
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)):
                    continue
                target = node.func.value
                kname = target.id if isinstance(target, ast.Name) else None
                if kname == "kern":            # `act_quant_mxfp8` picks one of its two kernels
                    kname = "_act_quant_mx_kernel"
                if kname not in names:
                    continue
                seen.add(kname)
                with self.subTest(file=path, kernel=kname, line=node.lineno):
                    self.assertFalse(any(k.arg in ("PDL", "launch_pdl") for k in node.keywords),
                                     "PDL / launch_pdl set by hand: use **_pdl.kw(device)")
                    spread = [k.value for k in node.keywords if k.arg is None]
                    self.assertTrue(any(ast.unparse(v).startswith("_pdl.kw(") for v in spread),
                                    "launch without **_pdl.kw(device)")
            self.assertTrue(seen, f"no launch found in {path}")


class PdlSwitchTest(unittest.TestCase):
    def setUp(self):
        pdl.reset()

    def tearDown(self):
        pdl.reset()

    def test_switch_values(self):
        self.assertTrue(pdl.requested({}))              # on by default since 2026-11-22
        self.assertFalse(pdl.requested({"TND_PDL": "0"}))
        self.assertTrue(pdl.requested({"TND_PDL": "1"}))
        with self.assertRaises(ValueError):
            pdl.requested({"TND_PDL": "yes"})

    def test_off_below_sm90_and_without_a_gpu_even_when_asked(self):
        self.assertIn("griddepcontrol", pdl.unsupported_reason((8, 9)))
        self.assertIn("griddepcontrol", pdl.unsupported_reason((8, 0)))
        self.assertEqual("no CUDA device", pdl.unsupported_reason(None))
        with mock.patch.dict(os.environ, {"TND_PDL": "1"}), \
                mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual({}, pdl.kw("cpu"))
            self.assertFalse(pdl.pdl_on("cpu"))

    def test_zero_launches_plainly(self):
        with mock.patch.dict(os.environ, {"TND_PDL": "0"}):
            self.assertEqual({}, pdl.kw())
        pdl.reset()
        with mock.patch.dict(os.environ, {"TND_PDL": "1"}), \
                mock.patch.object(pdl, "unsupported_reason", return_value=""), \
                mock.patch.object(pdl, "_index", return_value=0), \
                mock.patch("torch.cuda.get_device_capability", return_value=(10, 0)):
            self.assertEqual({"PDL": True, "launch_pdl": True}, pdl.kw("cuda:0"))


if __name__ == "__main__":
    unittest.main()
