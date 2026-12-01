"""FlashInfer's DeepSeek-V4 sparse MLA decode (`tnd.kernels.v4_fi_sparse_decode`) computes
the same attention as `sparse_attn_2src` over TND's arenas, including -1 holes in the entry
list and an entry width that is not a multiple of 4, eagerly and inside a CUDA graph, at
1 to 2,048 rows (every size `calibrate` can turn it on for), and on two streams at once.

SM100/SM103 with FlashInfer's `trtllm_paged_attention_decode_sparse_mla_dsv4` only."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

import torch  # noqa: E402


def _ok() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        return False
    from tnd.kernels import v4_fi_sparse_decode as F
    return F._op() is not None


@unittest.skipUnless(_ok(), "needs SM100/SM103 and FlashInfer's DSV4 sparse MLA decode")
class FlashInferSparseDecodeTest(unittest.TestCase):
    H, D = 64, 512

    def _case(self, B, K2, hole, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        win = (torch.randn(4096, self.D, device="cuda", generator=g) * 0.5).bfloat16()
        ent = (torch.randn(2048, self.D, device="cuda", generator=g) * 0.5).bfloat16()
        sink = torch.randn(self.H, device="cuda", generator=g)
        q = torch.randn(B, 1, self.H, self.D, device="cuda", generator=g).bfloat16()
        # a live row's window always holds its own token: 1..128 ids, left-packed
        nw = torch.randint(1, 129, (B, 1), device="cuda", generator=g)
        j = torch.arange(128, device="cuda")
        widx = torch.where(j < nw, torch.randint(0, 4096, (B, 128), device="cuda", generator=g), -1).int()
        eidx = None
        if K2:
            eidx = torch.randint(0, 2048, (B, K2), device="cuda", generator=g).int()
            eidx = torch.where(torch.rand(B, K2, device="cuda", generator=g) < hole, -1, eidx)
        return q, win, ent if K2 else None, widx, eidx, sink

    def test_matches_the_split_kernel_oracle(self):
        from tnd.kernels import v4_fi_sparse_decode as F
        from tnd.kernels.v4_sparse_attn_split import sparse_attn_2src_torch
        # 256 rows and up: trtllm-gen's persistent scheduler loops several row tiles per CTA
        for B, K2, hole in ((1, 512, 0.0), (33, 512, 0.4), (33, 37, 0.3), (5, 0, 0.0),
                            (256, 512, 0.3), (512, 512, 0.3), (2048, 512, 0.3)):
            q, win, ent, widx, eidx, sink = self._case(B, K2, hole, seed=B * 1000 + K2)
            ref = sparse_attn_2src_torch(q[:, 0].float(), win.float(), widx,
                                         ent.float() if ent is not None else None, eidx,
                                         sink, self.D ** -0.5)
            out = F.decode(q, win, ent, F.index_table(widx, eidx), sink, self.D ** -0.5)[:, 0]
            err = (out.float() - ref.float()).abs().max().item()
            self.assertLess(err, 1e-2, f"B={B} K2={K2} hole={hole}: max abs {err}")

    def test_replays_in_a_cuda_graph(self):
        from tnd.kernels import v4_fi_sparse_decode as F
        q, win, ent, widx, eidx, sink = self._case(16, 512, 0.2, seed=7)
        F._buffers(q.device, 16, self.H, graph=True)     # before the capture, as `calibrate` does
        fn = lambda: F.decode(q, win, ent, F.index_table(widx, eidx), sink, self.D ** -0.5)  # noqa: E731
        eager = fn()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, eager))

    def test_two_streams_at_once(self):
        """L1-C: an eager call on the prefill side stream while another stream decodes.
        Each stream has its own workspace and multi-CTA counter, so both get the
        one-stream answer."""
        from tnd.kernels import v4_fi_sparse_decode as F
        cases = [self._case(B, 512, 0.2, seed=20 + B) for B in (1, 16)]
        run = lambda c: F.decode(c[0], c[1], c[2], F.index_table(c[3], c[4]), c[5],  # noqa: E731
                                 self.D ** -0.5)
        refs = [run(c) for c in cases]
        streams = [torch.cuda.Stream() for _ in cases]
        for s in streams:
            s.wait_stream(torch.cuda.current_stream())
        outs = []
        for _ in range(200):
            for c, s in zip(cases, streams):
                with torch.cuda.stream(s):
                    outs.append(run(c))
        torch.cuda.synchronize()
        bad = sum(not torch.equal(o, refs[i % 2]) for i, o in enumerate(outs))
        self.assertEqual(bad, 0, f"{bad}/{len(outs)} outputs differ from the one-stream answer")


if __name__ == "__main__":
    unittest.main()
