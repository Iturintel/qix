"""`kernels/v4_index_lists.prefill_index_lists` against `index_lists` + the
where/arange glue of the split-kernel branch: exact equality of both flat lists
(window, HCA entries, CSA selection), ragged batch and single prompt. GPU only."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402


def _torch_lists(b, s, W, n_raw, n_c, ratio, lengths, sel, dev):
    from tnd.dsa_index import compress_slot_idxs, window_slot_idxs, window_slot_idxs_batched
    kw = min(s, W)
    if lengths is not None:
        win = window_slot_idxs_batched(W, s, lengths, device=dev)
    else:
        win = window_slot_idxs(W, s, 0, device=dev).unsqueeze(0).expand(b, -1, -1)
    parts = [win]
    if sel is not None:
        parts.append(sel)
    elif n_c > 0:
        c = compress_slot_idxs(ratio, s, 0, n_raw, device=dev, lengths=lengths)
        if c.dim() == 2:
            c = c.unsqueeze(0).expand(b, -1, -1)
        parts.append(c)
    idxs = torch.cat(parts, dim=-1).to(torch.int64)
    ar = torch.arange(b, device=dev).view(b, 1, 1)
    i1 = idxs[..., :kw]
    i1 = torch.where(i1 >= 0, i1 + ar * n_raw, i1).reshape(b * s, kw)
    i2 = None
    if idxs.shape[-1] > kw:
        i2 = idxs[..., kw:] - n_raw
        i2 = torch.where(i2 >= 0, i2 + ar * n_c, torch.full_like(i2, -1)).reshape(b * s, -1)
    return i1, i2


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA + Triton")
class FusedIndexListsTest(unittest.TestCase):
    def _check(self, b, s, W, ratio, lengths, csa, seed=0):
        from tnd.kernels.v4_index_lists import prefill_index_lists
        dev = "cuda"; torch.manual_seed(seed)
        n_raw = s
        n_c = s // ratio
        L = torch.tensor(lengths, device=dev) if lengths is not None else None
        sel = None
        if csa and n_c > 0:
            k = min(512, n_c)
            sel = torch.randint(0, n_c, (b, s, k), device=dev) + n_raw
            sel[torch.rand(b, s, k, device=dev) < 0.3] = -1
        i1_ref, i2_ref = _torch_lists(b, s, W, n_raw, n_c, ratio, L, sel, dev)
        i1, i2 = prefill_index_lists(b, s, W, n_raw, n_c, ratio, L, sel, n_raw, dev)
        self.assertTrue(torch.equal(i1_ref, i1), "window lists differ")
        if i2_ref is None:
            self.assertIsNone(i2)
        else:
            self.assertTrue(torch.equal(i2_ref, i2), "compressed lists differ")

    def test_hca_ragged(self):
        self._check(3, 300, 128, 128, [300, 133, 7], csa=False)

    def test_hca_short_no_entries(self):
        self._check(2, 60, 128, 128, [60, 5], csa=False)

    def test_csa_selection_ragged(self):
        self._check(3, 300, 128, 4, [300, 133, 7], csa=True)

    def test_single_prompt_no_lengths(self):
        self._check(1, 512, 128, 4, None, csa=True)

    def test_window_only_layer(self):
        from tnd.kernels.v4_index_lists import prefill_index_lists
        L = torch.tensor([200, 50], device="cuda")
        i1, i2 = prefill_index_lists(2, 200, 128, 200, 0, 1, L, None, 200, "cuda")
        i1_ref, _ = _torch_lists(2, 200, 128, 200, 0, 1, L, None, "cuda")
        self.assertIsNone(i2); self.assertTrue(torch.equal(i1_ref, i1))


if __name__ == "__main__":
    unittest.main()
