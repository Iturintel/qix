"""TND_MOE_ALIGN_RUNTIME_NUMEL: the MoE aligner with ``numel`` as a runtime int.

The four stage-1 / stage-4 aligner kernels in
``python/tnd/kernels/fused_moe_triton.py`` take ``numel`` and
``tokens_per_thread`` as ``tl.constexpr``, so every new routed-slot count
compiles two kernels while serving. ``TND_MOE_ALIGN_RUNTIME_NUMEL=1`` makes the
two drivers (``moe_align_block_size_triton`` behind ``moe_align_block_size``,
and ``moe_align_block_size_padded``) launch the ``*_rt`` twins instead: the same
bodies with both arguments as runtime ints and ``do_not_specialize`` on them.

What this file checks:

* ``EnvParseTest`` (no GPU, no torch): ``1`` is on; unset, empty, ``0`` are
  off; anything else raises. The parser is lifted out of the module source
  with ``ast``, so it runs on a host without Triton.
* ``GpuOnOffReferenceTest``: both drivers, switch on and off, against a torch
  reference, over many numel values, four expert counts and block sizes 16 and
  64, including sentinel-padded and ``-1``-folded inputs on the padded driver.
  ``sorted_token_ids``, ``expert_ids[:num_post // block]`` and ``num_post`` must
  be bit-equal between on, off and the reference.
* ``GpuNoRecompileTest``: with the switch on, after the first call, 100+ new
  numel values (all three of Triton's int classes: == 1, divisible by 16,
  other) add no entry to the kernels' in-memory cache and no directory to a
  temporary ``TRITON_CACHE_DIR``. The switch off, over three new values, must
  add entries: that proves the check can fail.

The drivers read the module global ``_MOE_ALIGN_RUNTIME_NUMEL`` at call time,
so the GPU cases set it directly and restore it; no module reload.
"""
from __future__ import annotations

import ast
import contextlib
import glob
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY_DIR = REPO / "python"
FMT_PATH = PY_DIR / "tnd" / "kernels" / "fused_moe_triton.py"
ENV = "TND_MOE_ALIGN_RUNTIME_NUMEL"

try:
    import torch
    _HAVE_TORCH = True
except Exception:  # noqa: BLE001
    torch = None
    _HAVE_TORCH = False


# ----------------------------------------------------------------------
# No GPU: the env parser.
# ----------------------------------------------------------------------
def _load_env_parser():
    """``_moe_align_runtime_numel_from_env`` compiled alone from the source."""
    tree = ast.parse(FMT_PATH.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "_moe_align_runtime_numel_from_env")
    ns = {"os": os}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(FMT_PATH), "exec"), ns)
    return ns["_moe_align_runtime_numel_from_env"], tree


@contextlib.contextmanager
def _env(value):
    old = os.environ.get(ENV)
    try:
        if value is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = value
        yield
    finally:
        if old is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = old


class EnvParseTest(unittest.TestCase):
    def setUp(self):
        self.parse, self.tree = _load_env_parser()

    def test_on(self):
        for v in ("1", " 1 "):
            with _env(v):
                self.assertTrue(self.parse(), v)

    def test_off(self):
        for v in (None, "", "0", " 0"):
            with _env(v):
                self.assertFalse(self.parse(), repr(v))

    def test_invalid_raises(self):
        for v in ("2", "true", "on", "yes", "-1", "01"):
            with _env(v), self.assertRaisesRegex(ValueError, ENV):
                self.parse()

    def test_read_once_at_import(self):
        """The module global is assigned from the parser at module level."""
        hits = [n for n in self.tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "_MOE_ALIGN_RUNTIME_NUMEL"
                        for t in n.targets)
                and isinstance(n.value, ast.Call)
                and getattr(n.value.func, "id", None) == "_moe_align_runtime_numel_from_env"]
        self.assertEqual(len(hits), 1)


# ----------------------------------------------------------------------
# GPU-gated: the real Triton kernels.
# ----------------------------------------------------------------------
def _gpu_ready():
    if not _HAVE_TORCH:
        return False, "torch unavailable"
    try:
        import triton  # noqa: F401
        sys.path.insert(0, str(PY_DIR))
        import tnd.kernels.fused_moe_triton  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return False, f"real triton stack unavailable: {exc}"
    if not torch.cuda.is_available():
        return False, "no CUDA device"
    return True, ""


_GPU_OK, _GPU_WHY = _gpu_ready()


@contextlib.contextmanager
def _switch(fmt, on):
    # This file tests the legacy 4-stage path, which the fused aligner replaced
    # as the default; TND_MOE_ALIGN_LEGACY=1 is its switch.
    old, old_legacy = fmt._MOE_ALIGN_RUNTIME_NUMEL, fmt._MOE_ALIGN_LEGACY
    fmt._MOE_ALIGN_RUNTIME_NUMEL, fmt._MOE_ALIGN_LEGACY = on, True
    try:
        yield
    finally:
        fmt._MOE_ALIGN_RUNTIME_NUMEL, fmt._MOE_ALIGN_LEGACY = old, old_legacy


def _reference(ids, block, num_experts):
    """Per expert, its slot indices in ascending order, padded to ``block``
    with the sentinel ``numel``. Ids ``>= num_experts`` get no block."""
    ids = ids.long().cpu()
    numel = ids.numel()
    order = torch.argsort(ids, stable=True)
    counts = torch.bincount(ids.clamp(max=num_experts), minlength=num_experts + 1)
    sorted_ids, expert_ids, start = [], [], 0
    for e in range(num_experts):
        n = int(counts[e])
        nb = -(-n // block)
        sorted_ids += order[start:start + n].tolist() + [numel] * (nb * block - n)
        expert_ids += [e] * nb
        start += n
    return sorted_ids, expert_ids, len(sorted_ids)


def _numels(num_experts, seed):
    fixed = {1, 2, 15, 16, 17, num_experts - 1, num_experts, num_experts + 1,
             4 * num_experts + 3, 4095, 4097}
    rng = random.Random(seed)
    return sorted(n for n in fixed | {rng.randint(1, 70_000) for _ in range(4)} if n >= 1)


@unittest.skipUnless(_GPU_OK, _GPU_WHY)
class GpuOnOffReferenceTest(unittest.TestCase):
    EXPERTS = (4, 16, 64, 256)
    BLOCKS = (16, 64)

    @classmethod
    def setUpClass(cls):
        import tnd.kernels.fused_moe_triton as fmt
        cls.fmt = fmt
        cls.gen = torch.Generator().manual_seed(20261120)

    def _run_both(self, driver, ids, block, num_experts):
        """(switch off, switch on) outputs of one driver call."""
        outs = []
        for on in (False, True):
            with _switch(self.fmt, on):
                outs.append(driver(ids, block, num_experts))
        torch.cuda.synchronize()
        return outs

    def _cases(self, salt):
        for num_experts in self.EXPERTS:
            for block in self.BLOCKS:
                for numel in _numels(num_experts, num_experts * block + salt):
                    yield num_experts, block, numel

    def _check(self, driver, ids, block, num_experts):
        off, on = self._run_both(driver, ids, block, num_experts)
        ref_sorted, ref_eids, ref_post = _reference(ids, block, num_experts)
        ctx = f"{driver.__name__} E={num_experts} block={block} numel={ids.numel()}"
        for name, (s, e, p) in (("off", off), ("on", on)):
            n = int(p[0])
            self.assertEqual(n, ref_post, f"{ctx} {name}: num_post")
            self.assertEqual(s[:n].cpu().tolist(), ref_sorted, f"{ctx} {name}: sorted_token_ids")
            self.assertTrue(bool((s[n:] == ids.numel()).all()), f"{ctx} {name}: tail sentinel")
            self.assertEqual(e[:n // block].cpu().tolist(), ref_eids, f"{ctx} {name}: expert_ids")
        n = int(off[2][0])
        self.assertTrue(torch.equal(off[0], on[0]), f"{ctx}: sorted_token_ids on != off")
        self.assertTrue(torch.equal(off[1][:n // block], on[1][:n // block]),
                        f"{ctx}: expert_ids on != off")
        self.assertTrue(torch.equal(off[2], on[2]), f"{ctx}: num_post on != off")

    def _ids(self, numel, hi):
        return torch.randint(0, hi, (numel,), generator=self.gen, dtype=torch.int32).cuda()

    def test_vendored_driver(self):
        for num_experts, block, numel in self._cases(0):
            ids = self._ids(numel, num_experts)
            self._check(self.fmt.moe_align_block_size, ids, block, num_experts)

    def test_padded_driver_with_sentinel_tail(self):
        for num_experts, block, numel in self._cases(1):
            ids = self._ids(numel, num_experts + 1)
            ids[numel - numel // 4:] = num_experts  # an EP packet's sentinel tail
            self._check(self.fmt.moe_align_block_size_padded, ids, block, num_experts)

    def test_padded_driver_with_folded_minus_one(self):
        fold = self.fmt._sentinel_out_of_slice
        for num_experts in (16, 64):
            for block in self.BLOCKS:
                for numel in (17, 1000, 4097):
                    ids = self._ids(numel, num_experts + 8)
                    ids[torch.rand(numel, generator=self.gen).cuda() < 0.3] = -1
                    folded = fold(ids, num_experts)
                    self._check(self.fmt.moe_align_block_size_padded, folded, block, num_experts)


@unittest.skipUnless(_GPU_OK, _GPU_WHY)
class GpuNoRecompileTest(unittest.TestCase):
    E, BLOCK = 16, 64
    # == 1, divisible by 16, other: Triton's three classes of a plain int.
    NEW_NUMELS = [1, 16, 2048] + list(range(1001, 1101))

    def setUp(self):
        import tnd.kernels.fused_moe_triton as fmt
        self.fmt = fmt
        self.cache_dir = tempfile.mkdtemp(prefix="tnd_triton_cache_")
        self.old_cache_dir = os.environ.get("TRITON_CACHE_DIR")
        os.environ["TRITON_CACHE_DIR"] = self.cache_dir

    def tearDown(self):
        if self.old_cache_dir is None:
            os.environ.pop("TRITON_CACHE_DIR", None)
        else:
            os.environ["TRITON_CACHE_DIR"] = self.old_cache_dir

    def _counts(self, kernels):
        dev = torch.cuda.current_device()
        mem = [len(k.device_caches[dev][0]) for k in kernels]
        disk = [len(glob.glob(os.path.join(self.cache_dir, "*", f"{k.fn.__name__}.json")))
                for k in kernels]
        return mem, disk

    def _call(self, driver, numel, padded):
        hi = self.E + 1 if padded else self.E
        ids = torch.randint(0, hi, (numel,), dtype=torch.int32, device="cuda")
        driver(ids, self.BLOCK, self.E)

    def _new_entries(self, on, padded, numels):
        driver = (self.fmt.moe_align_block_size_padded if padded
                  else self.fmt.moe_align_block_size)
        kernels = self.fmt._align_stage_pair(padded, on)
        with _switch(self.fmt, on):
            self._call(driver, 1000, padded)
            torch.cuda.synchronize()
            before = self._counts(kernels)
            for numel in numels:
                self._call(driver, numel, padded)
            torch.cuda.synchronize()
            after = self._counts(kernels)
        return [[a - b for a, b in zip(x, y)] for x, y in zip(after, before)]

    def test_on_no_new_cache_entry(self):
        for padded in (False, True):
            mem, disk = self._new_entries(True, padded, self.NEW_NUMELS)
            self.assertEqual(mem, [0, 0], f"padded={padded}: in-memory entries")
            self.assertEqual(disk, [0, 0], f"padded={padded}: TRITON_CACHE_DIR entries")

    def test_off_still_compiles_per_numel(self):
        """The control: the constexpr kernels add entries, so the check above can fail."""
        for padded in (False, True):
            mem, disk = self._new_entries(False, padded, [70_001, 70_002, 70_003])
            self.assertEqual(mem, [3, 3], f"padded={padded}: in-memory entries")
            self.assertEqual(disk, [3, 3], f"padded={padded}: TRITON_CACHE_DIR entries")


if __name__ == "__main__":
    unittest.main()
