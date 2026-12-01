"""The V4 tensor-parallel flag defaults on `develop`, pinned to what was measured.

Every default below was set from a node measurement, and a drift back would be a
silent performance change — which `CLAUDE.md` calls a defect: "a setting that
silently slows the engine is a defect". Each assertion carries the run that set
it, so a future reader who wants to flip one knows which measurement to argue
with.

The tests read the accessor, never the environment variable's text, so a pin
cannot disagree with the code that acts on it. They also strip the variable
first: a default is only a default when nothing is set, and a developer with
`TND_V4_TP_DPA=1` exported would otherwise read a green suite as agreement.

Scope: the three TP defaults that exist on `develop`. PR #890 adds
`TND_V4_TP_FEED_ROWS`, `TND_V4_TP_FFN_PIECES`, `TND_V4_MX_PRODUCER` and
`TND_TP_SYMM`; those four are already correct on its branch (`31111719`) and
their pins belong in the commit that lands them.

Part of the V4 layout work, row L4.
"""

import os
import unittest
from pathlib import Path


class _NoEnv:
    """Remove the named variables for the body, restore them afterwards."""

    def __init__(self, *names: str) -> None:
        self._names = names
        self._saved: dict[str, str] = {}

    def __enter__(self) -> "_NoEnv":
        for name in self._names:
            if name in os.environ:
                self._saved[name] = os.environ.pop(name)
        return self

    def __exit__(self, *exc) -> None:
        for name, value in self._saved.items():
            os.environ[name] = value
        self._saved.clear()


class V4TpFlagDefaultsTest(unittest.TestCase):
    def test_dp_attention_off(self):
        """A1: data-parallel attention is 0.0 % served on four agreeing runs.

        The kernel gain is real — FlashMLA 22.3 → 5.2 ms, and the 8,192-row
        chunk step −41 % on the device — and it does not reach the served wall:
        8,417 against 8,418 at c32, 9,521 against 9,520 at c64. Four
        measurements agree (v121, the 2026-10-26 A1 run, the 2026-10-27 B300
        attempt, round 1b).
        """
        from tnd.config import tp_dp_attention

        with _NoEnv("TND_V4_TP_DPA"):
            self.assertFalse(
                tp_dp_attention(),
                "TND_V4_TP_DPA must default off: 0.0 % served at c32 and c64 "
                "on a fourth agreeing measurement, despite a real -41 % "
                "device-time win on the chunk step",
            )

    def test_decode_takes_the_all_reduce_form(self):
        """D1: two collectives per layer on decode, not sequence parallelism's four.

        Sequence parallelism's form issues 172 collectives per decode step
        (3.2 ms); the all-reduce form issues 86 (1.5 ms). Measured +5.4 % total
        tok/s per GPU at c8 and −1.3 ms ITL p50 at every concurrency
        (ledger v118, 4x B200, 2026-10-26).
        """
        from tnd.models.deepseek_v4_seqpar import decode_sequence_parallel

        with _NoEnv("TND_V4_TP_DECODE_SP"):
            self.assertFalse(
                decode_sequence_parallel(),
                "TND_V4_TP_DECODE_SP must default off so decode takes the "
                "all-reduce form: 86 collectives per step (1.5 ms) against "
                "sequence parallelism's 172 (3.2 ms)",
            )


class TpOneShotDefaultTest(unittest.TestCase):
    """The one-shot all-reduce stays opt-in; it measured slower than NCCL.

    22.8 / 26.8 / 37.6 / 39.3 µs at 8 KB / 64 KB / 512 KB / 1 MiB bf16 against
    NCCL's 19.5 / 18.9 / 19.9 / 20.6, worsening toward its 1 MiB cap. The
    premise held — NCCL is flat at 19–21 µs from 8 KB to 1 MB, so a decode step
    pays per-call overhead rather than bandwidth — but the kernel did not
    deliver it. It is kept only because it is bitwise reproducible (0.0 relative
    error in fp32 up to the cap).

    The gate is in C++ and this suite is GPU-free, so the pin reads the source's
    own contract: an unset or non-"1" value must return before any setup.
    """

    def test_one_shot_requires_explicit_opt_in(self):
        root = Path(__file__).resolve().parents[1]
        src = (root / "csrc" / "distributed" / "tp_group.h").read_text()

        self.assertIn(
            'std::getenv("TND_TP_ONE_SHOT")',
            src,
            "tp_group.h should read TND_TP_ONE_SHOT; if the name moved, move "
            "this pin with it",
        )
        self.assertRegex(
            src,
            r'getenv\("TND_TP_ONE_SHOT"\)[\s\S]{0,300}?!=\s*"1"[\s\S]{0,60}?return',
            "TND_TP_ONE_SHOT must stay opt-in: it shipped defaulting ON and "
            "was measured 2x slower than NCCL on 2026-10-28 (4xB200, world 4)",
        )


if __name__ == "__main__":
    unittest.main()
