"""Graph warm-ups and captures run on one stable stream per purpose (`tnd.graph_pool.stable_stream`).

1x B200, DeepSeek-V4-Flash, 2026-11-24: a
start that measured its memory probe ended its KV pool about 900 blocks smaller than a start
whose probe came from the startup cache. At the KV growth's settle it held 0.89 GiB more
allocated: 6 more FlashInfer sparse decode workspace sets (132 MiB per stream that ran the
kernel eagerly, `v4_fi_sparse_decode._buffers`) and DeepGEMM's per-stream buffers. The decode
graph runner warmed each bucket on a new `torch.cuda.Stream()` (the next of PyTorch's 32
pooled streams), and the measured probe captures every bucket twice.

CPU only: the CUDA stream constructor is replaced by a counting fake.
"""
from __future__ import annotations

import ast
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_PY = os.path.join(os.path.dirname(_HERE), "python")
sys.path.insert(0, _PY)

import torch  # noqa: E402

from tnd import graph_pool as gp  # noqa: E402


class _FakeStream:
    made = 0

    def __init__(self, *a, **k):
        _FakeStream.made += 1
        self.n = _FakeStream.made

    def wait_stream(self, other):
        pass


class _Case(unittest.TestCase):

    def setUp(self):
        # (getattr: the code before the fix has no `_STABLE`; the tests then fail on their
        # assertions, not here)
        self._stable_map = getattr(gp, "_STABLE", {})
        self._stable = dict(self._stable_map)
        self._stable_map.clear()
        _FakeStream.made = 0
        self._env = {k: os.environ.get(k) for k in ("TND_GRAPH_POOL_SHARE", "TND_OVERLAP_MODE",
                                                     "TND_OVERLAP_DECODE_FIRST")}
        # Both constructors the code may reach: the new `_new_stream`, and the
        # `torch.cuda.Stream()` the code before this fix called directly.
        self._patches = [mock.patch.object(torch.cuda, "Stream", _FakeStream),
                         mock.patch.object(torch.cuda, "is_available", return_value=True),
                         mock.patch.object(torch.cuda, "current_device", return_value=0)]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self._stable_map.clear()
        self._stable_map.update(self._stable)
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class StableStreamTest(_Case):

    def test_a_name_gets_one_stream_for_the_whole_process(self):
        """The case the fix makes true: a second capture round (the served pool after the
        probe pool, `GenerationModelRunner._release_kv` in between) warms up on the stream
        the first round used, so no per-stream buffer is made twice."""
        first = [gp.warmup_stream() for _bucket in (1, 2, 4, 8, 16, 32, 64, 128)]
        gp.reset_shared_pools()                     # the probe's graphs released
        second = [gp.warmup_stream("cuda:0") for _bucket in (1, 2, 4, 8, 16, 32, 64, 128)]
        self.assertEqual(len({id(s) for s in first + second}), 1)
        self.assertEqual(_FakeStream.made, 1)
        # another purpose, or another device, is another stream
        self.assertIsNot(gp.stable_stream("capture:select_p"), first[0])
        self.assertIsNot(gp.stable_stream("warmup", "cuda:1"), first[0])
        self.assertEqual(gp.stable_streams(), [("capture:select_p", 0), ("warmup", 0),
                                               ("warmup", 1)])

    def test_the_prefill_pool_keeps_its_capture_stream_across_reset(self):
        """The boundary: the shared pool's handle is renewed after the probe (`reset`), its
        capture stream is not. Before the fix `_Registry._stream("prefill")` made a new
        `torch.cuda.Stream()` for every group it made, so this fails on the old code."""
        os.environ["TND_GRAPH_POOL_SHARE"] = "1"
        os.environ["TND_OVERLAP_MODE"] = "1"
        os.environ["TND_OVERLAP_DECODE_FIRST"] = "0"   # one pool per side: a "prefill" group
        reg = gp._Registry()
        n = [0]

        def handle():
            n[0] += 1
            return (0, n[0])
        reg._make_handle = handle
        with mock.patch("tnd.config.overlap_enabled", return_value=True):
            self.assertEqual(gp.group_of("chunk"), "prefill")
            h1, s1 = reg.get("chunk")
            reg.reset()
            h2, s2 = reg.get("prefill")
        self.assertNotEqual(h1, h2, "the pool handle is new after reset")
        self.assertIs(s1, s2, "the capture stream is the same one")


class NoPooledStreamPerWarmupTest(unittest.TestCase):
    """The check that would have caught the defect on a CPU: no graph warm-up or capture
    site asks PyTorch's pool for a new stream. Each new pooled stream that runs an eager
    forward adds a workspace set (132 MiB) and DeepGEMM's per-stream buffers for good."""

    #: the sites allowed a `torch.cuda.Stream(...)` call, by enclosing function: each runs
    #: once per process or only after an out-of-memory dropped a pool
    ALLOWED = {
        "graph_pool.py": {"_new_stream", "_stream"},          # the constructor; default capture stream, once
        "deepseek_v4_runner.py": {"_setup_mega_ffn", "_calibrate_mhc_dg",   # default capture stream, once
                                  "capture_all", "capture_chunk_graph_set"},  # after an OOM drop
        "model_runner.py": {"_forward_overlap"},              # the overlap split's two streams, once
    }
    FILES = ("graph_pool.py", "cuda_graph.py", "prefill_cuda_graph.py", "verify_cuda_graph.py",
             "model_runner.py", "models/deepseek_v4_runner.py")

    def test_no_graph_warm_up_asks_for_a_new_pooled_stream(self):
        found = []
        for rel in self.FILES:
            path = os.path.join(_PY, "tnd", rel)
            tree = ast.parse(open(path).read())
            allowed = self.ALLOWED.get(os.path.basename(rel), set())

            class V(ast.NodeVisitor):
                def __init__(self):
                    self.fn = []

                def visit_FunctionDef(self, node):
                    self.fn.append(node.name)
                    self.generic_visit(node)
                    self.fn.pop()

                visit_AsyncFunctionDef = visit_FunctionDef

                def visit_Call(self, node):
                    f = node.func
                    if (isinstance(f, ast.Attribute) and f.attr == "Stream"
                            and isinstance(f.value, ast.Attribute) and f.value.attr == "cuda"
                            and (not self.fn or self.fn[-1] not in allowed)):
                        found.append(f"{rel}:{node.lineno} in {self.fn[-1] if self.fn else '<module>'}")
                    self.generic_visit(node)
            V().visit(tree)
        self.assertEqual(found, [], "use tnd.graph_pool.warmup_stream / stable_stream")


if __name__ == "__main__":
    unittest.main()
