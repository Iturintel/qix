"""`count_select_faults` on a GPU (row H1): the one-launch
device count of a selecting step's faults equals the torch form it replaces,
``(valid & ~keyed[blocks]).sum()`` and ``overflow.sum()``, and a selecting-shaped graph that
counts with it holds no memset node (the torch form's multi-block reduce adds one, and that
node made the 4-row selecting graph's launch 0.36 ms of host time on 1x B200).
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

CUDA = torch.cuda.is_available()
MEMSET = 2            # cudaGraphNodeTypeMemset


def _node_types(g) -> list:
    """The node types of a graph captured with ``keep_graph=True`` (cudaGraphNodeType)."""
    import ctypes
    import glob
    root = os.path.dirname(torch.__file__)
    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    libs = sorted(glob.glob(os.path.join(root, "..", "nvidia", "cuda_runtime", "lib", "libcudart.so*"))
                  + glob.glob(os.path.join(root, "..", "nvidia", "cu*", "lib", "libcudart.so*"))
                  + glob.glob(os.path.join(root, "lib", "libcudart*.so*"))
                  + glob.glob(os.path.join(cuda, "lib64", "libcudart.so*")))
    if not libs:
        raise unittest.SkipTest("no libcudart next to torch")
    rt = ctypes.CDLL(libs[0])
    raw = ctypes.c_void_p(g.raw_cuda_graph())
    n = ctypes.c_size_t(0)
    rt.cudaGraphGetNodes(raw, None, ctypes.byref(n))
    nodes = (ctypes.c_void_p * n.value)()
    rt.cudaGraphGetNodes(raw, nodes, ctypes.byref(n))
    out = []
    for i in range(n.value):
        t = ctypes.c_int(0)
        rt.cudaGraphNodeGetType(ctypes.c_void_p(nodes[i]), ctypes.byref(t))
        out.append(t.value)
    return out


@unittest.skipUnless(CUDA, "needs a GPU")
class SelectFaultsGpuTest(unittest.TestCase):
    def _plan(self, B, Kc, nblocks, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        n = torch.randint(0, Kc + 1, (B,), device="cuda", generator=g)
        valid = torch.arange(Kc, device="cuda")[None] < n[:, None]
        blocks = torch.randint(0, nblocks, (B, Kc), device="cuda", generator=g)
        keyed = torch.rand(nblocks, device="cuda", generator=g) < 0.9
        over = n > Kc // 2
        return valid, blocks, keyed, over

    def test_counts_equal_the_torch_form(self):
        from tnd.kernels.v4_index_score import count_select_faults
        for B, Kc in ((1, 65536), (4, 65536), (3, 5000), (64, 2048)):
            for with_over in (True, False):
                with self.subTest(B=B, Kc=Kc, over=with_over):
                    valid, blocks, keyed, over = self._plan(B, Kc, 6409, seed=B + Kc)
                    faults = torch.tensor([5, 7], dtype=torch.int64, device="cuda")
                    count_select_faults(valid, blocks, keyed, over if with_over else None, faults)
                    want0 = 5 + int((valid & ~keyed[blocks]).sum())
                    want1 = 7 + (int(over.sum()) if with_over else 0)
                    self.assertEqual([want0, want1], faults.tolist())

    def test_all_keyed_adds_nothing_and_the_graph_has_no_memset(self):
        from tnd.kernels.v4_index_score import count_select_faults
        valid, blocks, keyed, over = self._plan(4, 65536, 6409, seed=1)
        keyed.fill_(True)
        faults = torch.zeros(2, dtype=torch.int64, device="cuda")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            count_select_faults(valid, blocks, keyed, None, faults)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(g):
            count_select_faults(valid, blocks, keyed, None, faults)
        self.assertNotIn(MEMSET, _node_types(g))
        # the torch form it replaces does add one (what made the 4-row graph's launch slow)
        t = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(t):
            faults[0:1].add_((valid & ~keyed[blocks]).sum().view(1))
        self.assertIn(MEMSET, _node_types(t))
        faults.zero_()
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual([0, 0], faults.tolist())
        keyed[blocks[0, 0]] = False
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(int((valid & ~keyed[blocks]).sum()), int(faults[0]))


if __name__ == "__main__":
    unittest.main()
