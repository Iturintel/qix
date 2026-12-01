"""The fused prefill with the joint input GEMM (TND_V4_FUSED_PREFILL_JOINT=1) equals
the same prefill with six separate projections: logits and every arena, on the
small GPU model. Also the fused index lists / indexer / compressor against the torch
prefill chain end to end (all fusion switches off vs on)."""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA + Triton")
class FusedPrefillEndToEndTest(unittest.TestCase):
    def _prefill(self, env: dict):
        from test_v4_cuda_graph_safety import BS, _Cache, stacked_model
        dev = torch.device("cuda")
        with unittest.mock.patch.dict(os.environ, {"TND_V4_FUSED_PREFILL": "1", **env}):
            torch.manual_seed(3)
            m = stacked_model("cuda")
            cache = _Cache()
            toks = torch.randint(0, 64, (2, 40), device=dev)
            lens = [40, 23]
            ids = torch.cat([toks[0, :40], toks[1, :23]])
            pos = torch.cat([torch.arange(40, device=dev), torch.arange(23, device=dev)])
            bt = torch.tensor([[1], [2]], device=dev)
            slots = torch.cat([1 * BS + torch.arange(40, device=dev), 2 * BS + torch.arange(23, device=dev)])
            qsl = torch.tensor([0, 40, 63], device=dev)
            with torch.no_grad():
                logits = m(ids, pos, kv_cache=cache, slot_mapping=slots, block_table=bt,
                           query_start_loc=qsl, num_prefills=2)
            # the trash slot / trash block are excluded: pad rows race into them by design
            arenas = {"pool": m._win.pool[:, :m._win.trash].clone()}
            for k, c in m._comps.items():
                live = torch.ones(c.m.shape[1], dtype=torch.bool, device=dev); live[c.trash_block] = False
                arenas[f"{k}.m"] = c.m[:, live].clone(); arenas[f"{k}.l"] = c.l[:, live].clone()
                arenas[f"{k}.acc"] = c.acc[:, live].clone(); arenas[f"{k}.entries"] = c.entries[:, live].clone()
            return logits.float().clone(), arenas

    def _compare(self, a, b, label, tol):
        """A smoke test on a random small model: the per-kernel tests are the exact
        gates; here small rounding differences can flip an indexer selection and
        then drift, so the bound is loose and the argmax of the read tokens must agree."""
        la, aa = a; lb, ab = b
        # only the last token of each prompt is read by the runner
        rows = [39, 62]
        self.assertTrue(torch.isfinite(la[rows]).all() and torch.isfinite(lb[rows]).all(), f"{label}: non-finite logits")
        # random weights leave near-ties at the top; the reference argmax must sit in
        # the other path's top-3 (the exact gates are the per-kernel tests + GSM8K)
        top3 = lb[rows].topk(3, dim=-1).indices
        self.assertTrue(bool((la[rows].argmax(-1, keepdim=True) == top3).any(-1).all()),
                        f"{label}: the reference argmax is outside the fused path's top-3")
        d = (la[rows] - lb[rows]).abs().max().item()
        self.assertLess(d / (la[rows].abs().max().item() + 1e-6), tol, f"{label}: logits differ by {d:.4g}")
        for k in aa:
            x, y = aa[k].float(), ab[k].float()
            self.assertTrue(torch.equal(torch.isfinite(x), torch.isfinite(y)), f"{label}: {k} finite pattern differs")
            fin = torch.isfinite(x)
            dd = (x[fin] - y[fin]).abs().max().item() if fin.any() else 0.0
            self.assertLess(dd / (x[fin].abs().max().item() + 1e-6) if fin.any() else 0.0, tol,
                            f"{label}: arena {k} differs by {dd:.4g}")

    def test_joint_gemm_equals_separate_projections(self):
        a = self._prefill({"TND_V4_FUSED_PREFILL_JOINT": "0"})
        b = self._prefill({"TND_V4_FUSED_PREFILL_JOINT": "1"})
        self._compare(a, b, "joint GEMM", 2e-2)

    def test_all_prefill_fusions_equal_the_torch_chain(self):
        off = {"TND_V4_FUSED_PREFILL_COMP": "0", "TND_V4_FUSED_PREFILL_INDEX": "0",
               "TND_V4_FUSED_PREFILL_LISTS": "0", "TND_V4_FUSED_PREFILL_JOINT": "0"}
        a = self._prefill(off)
        b = self._prefill({})
        self._compare(a, b, "all fusions", 0.25)


if __name__ == "__main__":
    unittest.main()
