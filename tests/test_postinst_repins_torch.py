"""The postinst causes the torch drift, so the postinst must repair it.

WHAT WENT WRONG. The repair for the torch-pin drift lived in
`scripts/tnd-vm-install-deb.sh`. That covered exactly one install path. Verified
on an 8xB300 (2026-09-03): a plain `dpkg -i tensor-native-driver_*.deb` --
which is what an operator types, and which was the only option on that node
because apt refused to act while `linux-headers-6.17.0-1022-gcp` sat
half-configured -- installed the package fine, and left:

    torch:      2.10.0+cu128   (drifted; 16 cu12 wheels resident)
    active_abi: cu128-torch2.10
    archs:      sm_80 sm_89 sm_90 sm_90a sm_100     <- NO sm_103

On an sm_103 card every TND kernel then returns
cudaErrorNoKernelImageForDevice, silently, because nothing in the selection
chain consults the GPU.

THE DRIFT IS CAUSED BY THE POSTINST ITSELF: it pip-installs FlashInfer, pip
cannot parse `torch-2.11.0+cu130.dist-info`, so it re-resolves torch. A repair
for a defect this script causes cannot live in a different script -- every other
entry point is broken by construction.

ORDER MATTERS: the repair must run BEFORE `tnd-abi-activate`, which is a few
lines further down in the same postinst. Activation is not wrong; it is correct
on wrong input, and it only gets one look.

Static tests: they read `debian/postinst`. No dpkg, no pip, no GPU.
"""
from __future__ import annotations

import os
import re
import subprocess
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_POSTINST = os.path.join(_REPO, "debian", "postinst")


def _src() -> str:
    with open(_POSTINST) as f:
        return f.read()


def _repair_block(s: str) -> str:
    i = s.find("RE-PIN TORCH IF INSTALLING FLASHINFER MOVED IT")
    assert i != -1, "the postinst re-pin block is gone"
    j = s.find("---- Create runtime directories ----", i)
    return s[i:j if j > i else i + 6000]


def _code_only(block: str) -> str:
    """Comments stripped. The block documents `--force-reinstall`, the
    `^nvidia-` hazard and `nvidia-ml-py` in prose as well as in code, so a
    naive substring search passes on a script that merely talks about doing the
    right thing."""
    out = []
    for line in block.split("\n"):
        if line.lstrip().startswith("#"):
            continue
        out.append(line)
    return "\n".join(out)


class TheRepairLivesInThePostinstTest(unittest.TestCase):

    def setUp(self):
        self.src = _src()

    def test_the_postinst_repins_torch_at_all(self):
        """THE REGRESSION. Before this, only tnd-vm-install-deb.sh did."""
        self.assertIn("RE-PIN TORCH IF INSTALLING FLASHINFER MOVED IT", self.src)

    def test_it_runs_before_abi_activation(self):
        """Activation is correct on wrong input and gets one look."""
        repair = self.src.find("RE-PIN TORCH IF INSTALLING")
        activate = self.src.find("FAT MULTI-ABI: activate")
        self.assertNotEqual(-1, activate, "the activation block moved")
        self.assertLess(repair, activate)

    def test_it_runs_after_the_flashinfer_install(self):
        """Repairing before the thing that breaks it would be a no-op -- which
        is precisely the bug the installer-side version had (its check ran at
        line ~225 while the DEB installed at ~383)."""
        fi = self.src.find("Installing FlashInfer (fast decode path)")
        repair = self.src.find("RE-PIN TORCH IF INSTALLING")
        self.assertNotEqual(-1, fi)
        self.assertLess(fi, repair)

    def test_it_captures_the_pre_install_torch(self):
        """Drift is detected by comparison, so the BEFORE value must be taken
        before FlashInfer runs."""
        pre = self.src.find("_tnd_torch_pre=")
        fi = self.src.find("Installing FlashInfer (fast decode path)")
        self.assertNotEqual(-1, pre)
        self.assertLess(pre, fi)


class TheRepairIsCompleteTest(unittest.TestCase):

    def setUp(self):
        self.code = _code_only(_repair_block(_src()))

    def test_force_reinstall_is_used(self):
        """pip treats an already-satisfied `torch==X` as done and never revisits
        the closure -- measured as a 30-second no-op that left the host broken."""
        self.assertIn("--force-reinstall", self.code)

    def test_no_cache_dir_is_used(self):
        self.assertIn("--no-cache-dir", self.code)

    def test_wrong_cuda_wheels_are_purged_before_the_reinstall(self):
        purge = self.code.find("pip uninstall")
        inst = self.code.find("--force-reinstall")
        self.assertNotEqual(-1, purge)
        self.assertLess(purge, inst)

    def test_the_purge_keys_on_the_cuda_suffix_not_all_of_nvidia(self):
        """`^nvidia-` takes nvidia-ml-py with it, which provides pynvml -- a
        FlashInfer dependency torch does not need. When that happened the engine
        fell back SILENTLY and the harness voided the arm."""
        self.assertIn("nvidia-.*-cu[0-9]+", self.code)
        self.assertIn("index($1, maj) == 0", self.code)

    def test_flashinfer_dependencies_are_restored(self):
        self.assertIn("nvidia-ml-py", self.code)
        self.assertIn("nvidia-cutlass-dsl", self.code)

    def test_the_cutlass_flavour_tracks_the_target_cuda_major(self):
        """A hardcoded [cu12] would be wrong on the CUDA-13 hosts this runs on."""
        self.assertIn("nvidia-cutlass-dsl[cu${_tnd_want_maj}]", self.code)

    def test_the_result_is_proven_by_import(self):
        """The mixed closure passed every version-string check and failed on the
        first import, so the version is not the test."""
        self.assertIn("import torch, torch.version", self.code)
        self.assertIn("import flashinfer", self.code)


class ItCannotKillThePostinstTest(unittest.TestCase):
    """This file runs under `set -e`, and an assignment inherits the exit status
    of its command substitution. That hazard already cost one silent
    half-configured install."""

    def setUp(self):
        self.block = _repair_block(_src())

    def test_every_assignment_from_a_substitution_has_a_fallback(self):
        bad = []
        for n, line in enumerate(self.block.split("\n"), 1):
            st = line.strip()
            if st.startswith("#"):
                continue
            if not re.match(r'_?[A-Za-z_][A-Za-z0-9_]*=\$\(', st):
                continue
            # A fallback may sit on a continuation line; join them.
            joined, k = line, n
            lines = self.block.split("\n")
            while joined.rstrip().endswith("\\") and k < len(lines):
                joined += lines[k]
                k += 1
            if "||" in joined or "| cut" in joined:
                continue
            bad.append(f"{n}: {st[:80]}")
        self.assertEqual([], bad, "unguarded under set -e:\n" + "\n".join(bad))

    def test_pip_failures_do_not_abort_the_install(self):
        """A failed re-pin must warn, not leave the package half-configured --
        the operator can still fix a warned host; a half-configured one blocks
        every later apt call."""
        code = _code_only(self.block)
        for frag in ("pip uninstall", "pip install"):
            i = code.find(frag)
            self.assertNotEqual(-1, i, frag)
        self.assertGreaterEqual(code.count("|| true") + code.count("|| echo"), 3)

    def test_it_is_skipped_entirely_when_the_host_had_no_torch(self):
        """Nothing to preserve, and `_tnd_torch_pre` is empty there."""
        self.assertIn('if [ -n "${_tnd_torch_pre}" ]; then', self.block)

    def test_the_postinst_parses(self):
        r = subprocess.run(["sh", "-n", _POSTINST], capture_output=True, text=True)
        self.assertEqual(0, r.returncode, r.stderr)

    def test_it_is_posix_sh_not_bash(self):
        """The postinst shebang is /bin/sh; a bashism here fails at install time
        on a dash host, where nothing would have tested it."""
        block = self.block
        for bashism in ("[[", "]]", "=~", "declare ", "local ", "${x^^}"):
            self.assertNotIn(bashism, block, f"bashism {bashism!r} in a /bin/sh script")


if __name__ == "__main__":
    unittest.main()
