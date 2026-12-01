"""`_serve_tnd` must reach its first call without an UnboundLocalError.

The defect this guards (PR #900, `1bd171d3`): `_serve_tnd` reads
`ep_world_size()` near its top, in the arguments of
`warn_if_single_gpu_on_a_multi_gpu_node`, but imports the name ~70 lines lower
(`from tnd.config import ep_world_size`). A `from ... import` anywhere in a
function makes the name local to the WHOLE function, so the early read raised
`UnboundLocalError` and every `python -m tnd.serve` exited before loading a
model. The unit tests of #900 called the warning directly and never entered
`_serve_tnd`, so CI stayed green.

The test enters `_serve_tnd` for real and stops it at the warning call with a
sentinel exception. Before the fix the call's arguments raise
`UnboundLocalError` first; after it, the sentinel arrives with the EP world the
function computed.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

import tnd.serve as serve  # noqa: E402


class _ReachedWarning(Exception):
    pass


class ServeTndReachesTheWarningTest(unittest.TestCase):
    def _run_until_warning(self, env: dict, ep_flag: int) -> dict:
        seen = {}

        def stop(tp_size, logger, ep_size=1):
            seen["tp_size"] = tp_size
            seen["ep_size"] = ep_size
            raise _ReachedWarning

        args = types.SimpleNamespace(tensor_parallel_size=1, expert_parallel_size=ep_flag)
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(serve, "warn_if_single_gpu_on_a_multi_gpu_node", side_effect=stop):
            with self.assertRaises(_ReachedWarning):
                serve._serve_tnd(args)
        return seen

    def test_single_gpu_reaches_the_warning(self):
        env = {k: v for k, v in os.environ.items() if k != "TND_EP_WORLD_SIZE"}
        with mock.patch.dict(os.environ, env, clear=True):
            seen = self._run_until_warning({}, ep_flag=1)
        self.assertEqual(seen, {"tp_size": 1, "ep_size": 1})

    def test_ep_env_world_is_passed_to_the_warning(self):
        seen = self._run_until_warning({"TND_EP_WORLD_SIZE": "4"}, ep_flag=1)
        self.assertEqual(seen["ep_size"], 4)


if __name__ == "__main__":
    unittest.main()
