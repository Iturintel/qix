"""EP+TP hybrid env-decision contract for ``tnd.serve.main``.

REGRESSION CONTEXT (2026-07-30)
``main()`` auto-enables hybrid EP+TP whenever the routed-expert count is evenly
divisible by the TP world. On a single-VM benchmark cell that is wrong: the
harness launches the ranks itself, EP bootstrap blocks waiting for a peer that
the cell never spawns, and the server dies after a 180s timeout. The harness
exports ``TND_MOE_EP_HYBRID=0`` to opt out, but the auto-detect overwrote it
unconditionally, so the opt-out silently did nothing (DeepSeek-V2-Lite @ TP=2).

Two properties are locked in here:

1. An explicit ``TND_MOE_EP_HYBRID=0`` suppresses the EP env (no
   ``TND_EP_WORLD_SIZE`` / ``TND_EP_RANK``).
2. Suppressing EP must NOT disturb the TP path. ``TND_TP_WORLD_SIZE`` is the
   trigger for the NCCL preload re-exec (``_NCCL_PRELOAD_TRIGGER_ENVS``), and
   multi-rank TP still needs that preload. A "fix" that skipped the whole
   ``tensor_parallel_size > 1`` block would satisfy (1) and break TP.

The real ``main()`` code path runs; only the side-effecting tail
(``_ep_nccl_preload_guard`` re-exec and ``_serve_tnd``) is patched out, so the
env decision under test is the production one, not a copy.
"""

import os
import sys
import unittest
from unittest.mock import patch

python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)

try:
    from tnd import serve as tnd_serve

    _SERVE_AVAILABLE = True
except ImportError:  # pragma: no cover - serve.py must stay torch-free at import
    _SERVE_AVAILABLE = False

_EP_VARS = ("TND_EP_WORLD_SIZE", "TND_EP_RANK", "TND_MOE_EP_HYBRID")
_TP_VARS = ("TND_TP_WORLD_SIZE", "TND_TP_RANK")


@unittest.skipUnless(_SERVE_AVAILABLE, "tnd.serve not importable")
class ServeEpHybridEnvTest(unittest.TestCase):
    """``TND_MOE_EP_HYBRID=0`` must be honoured without breaking TP."""

    def _run_main(self, env_overrides, tp_size=2, n_routed=64):
        """Run main() through the env-decision block and return os.environ.

        The model has ``n_routed`` routed experts, evenly divisible by
        ``tp_size`` — precisely the condition that triggers the auto-enable.
        """
        clean = {
            k: v
            for k, v in os.environ.items()
            if k not in _EP_VARS + _TP_VARS + ("MASTER_ADDR", "MASTER_PORT")
        }
        clean.update(env_overrides)

        argv = [
            "--model", "deepseek-ai/DeepSeek-V2-Lite",
            "--tensor-parallel-size", str(tp_size),
            "--tp-rank", "0",
        ]

        captured = {}

        with patch.dict(os.environ, clean, clear=True), \
             patch.object(tnd_serve, "_read_n_routed_experts", return_value=n_routed), \
             patch.object(tnd_serve, "_ep_nccl_preload_guard") as guard, \
             patch.object(tnd_serve, "_serve_tnd") as serve_fn, \
             patch.object(tnd_serve, "_find_tnd_serve", return_value=None):
            # A tree with build/tnd-serve would otherwise exec the C++ auto-config
            # launcher, which re-runs a real `python -m tnd.serve` and loads the model.
            tnd_serve.main(argv)
            # Snapshot inside the patched context; patch.dict restores on exit.
            captured["env"] = dict(os.environ)
            captured["guard_called"] = guard.called
            captured["served"] = serve_fn.called
        return captured

    def test_explicit_zero_suppresses_ep_env(self):
        """TND_MOE_EP_HYBRID=0 must prevent EP activation."""
        got = self._run_main({"TND_MOE_EP_HYBRID": "0"})
        env = got["env"]
        self.assertEqual(
            env.get("TND_MOE_EP_HYBRID"), "0",
            "explicit TND_MOE_EP_HYBRID=0 was overwritten by the auto-detect",
        )
        self.assertNotIn(
            "TND_EP_WORLD_SIZE", env,
            "EP world size was set despite the hybrid being disabled",
        )
        self.assertNotIn(
            "TND_EP_RANK", env,
            "EP rank was set despite the hybrid being disabled",
        )

    def test_disabling_ep_preserves_tp_preload_trigger(self):
        """Disabling EP must leave the TP NCCL preload trigger intact."""
        got = self._run_main({"TND_MOE_EP_HYBRID": "0"})
        env = got["env"]
        self.assertEqual(
            env.get("TND_TP_WORLD_SIZE"), "2",
            "TND_TP_WORLD_SIZE must still be set — it is the NCCL preload "
            "trigger for multi-rank TP",
        )
        self.assertEqual(env.get("TND_TP_RANK"), "0")
        self.assertIn(
            "TND_TP_WORLD_SIZE", tnd_serve._NCCL_PRELOAD_TRIGGER_ENVS,
            "TP world size is no longer a preload trigger; this test's "
            "premise (and the multi-rank TP path) needs revisiting",
        )
        self.assertTrue(
            got["guard_called"], "the NCCL preload guard must still run for TP"
        )

    def test_unset_still_auto_enables_ep(self):
        """Absent an explicit opt-out, the auto-enable behaviour is unchanged."""
        got = self._run_main({})
        env = got["env"]
        self.assertEqual(
            env.get("TND_MOE_EP_HYBRID"), "1",
            "auto-enable regressed: divisible expert count should turn EP on",
        )
        self.assertEqual(env.get("TND_EP_WORLD_SIZE"), "2")
        self.assertEqual(env.get("TND_EP_RANK"), "0")

    def test_opt_out_is_exact_match_not_truthiness(self):
        """Only the literal "0" opts out; "false"/"" must not silently disable."""
        for value in ("false", "no", ""):
            with self.subTest(value=value):
                env = self._run_main({"TND_MOE_EP_HYBRID": value})["env"]
                self.assertEqual(
                    env.get("TND_MOE_EP_HYBRID"), "1",
                    f"TND_MOE_EP_HYBRID={value!r} must not be treated as an "
                    "opt-out; only the literal '0' disables the hybrid",
                )

    def test_tp1_leaves_both_ep_and_tp_env_unset(self):
        """TP=1 is the single-GPU no-op path: no distributed env at all."""
        env = self._run_main({}, tp_size=1)["env"]
        for var in _EP_VARS + _TP_VARS:
            self.assertNotIn(
                var, env, f"{var} must not be set on the single-GPU path"
            )


if __name__ == "__main__":
    unittest.main()
