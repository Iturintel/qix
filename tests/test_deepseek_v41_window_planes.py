"""DeepSeek-V4.1 window planes, on the Python side (C1c).

The C++ block manager decides which block has which plane (its rules are pinned in
tests/test_block_manager.cpp and tests/test_scheduler_core.cpp). Here ``Book`` applies
the same hold rule to build plane tables, and the runner is checked against C0's
token-slot store:

1. With planes, the runner's logits equal the token-slot runner's bit for bit over:
   - a prompt in two chunks that split a block, where the chunk's middle blocks get
     no plane;
   - decode steps, alone and as a two-row batch;
   - a prefix hit that starts at a block whose plane was kept;
   - a hit whose last block lost its plane, which starts at an earlier block that
     kept one. Its logits also equal the eager model on the whole prompt.
2. The runner refuses a plane table it was not built for, and a missing one.
3. ``V41ServeModel``:
   - without the window, ``kv_bytes_per_block`` is the rest of the arenas;
   - ``prefill_reserve_bytes`` is the plane pool;
   - planes cannot change after the first forward;
   - the loader reads ``TND_WINDOW_PLANES``.
4. ``serve._v41_window_planes``:
   - P = 4 x max_num_seqs + cached, published for the loader and the C++ engine;
   - off by default;
   - a block size other than the window is refused.
5. ``ModelRunner._window_plane_kwarg`` passes the table only to a model that uses it.

    python3 -m pytest tests/test_deepseek_v41_window_planes.py -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

BS = 8          # the tiny config's window: planes need block_size == window
PLANES = 32


class Book:
    """The block manager's hold rule: before a step of ``s`` tokens from ``c``,
    the blocks overlapping [c - W + 1, c - 1] must have planes (they are read), and
    the blocks overlapping [c + s - W + 1, c + s - 1] get one (they are written and
    read next step). Planes are numbered apart from block ids, so a runner that
    addressed blocks instead of planes would read the wrong rows."""

    def __init__(self, window: int = BS):
        self.W, self.plane, self.next = window, {}, 0

    def need(self, x):
        if x <= 0:
            return []
        return list(range(max(0, x - self.W + 1) // BS, (x - 1) // BS + 1))

    def step(self, blocks, c, s):
        for i in self.need(c):
            assert blocks[i] in self.plane, f"block {blocks[i]} is read but has no plane"
        for i in self.need(c + s):
            if blocks[i] not in self.plane:
                self.plane[blocks[i]] = self.next
                self.next += 1

    def row(self, blocks, width):
        return [self.plane.get(b, -1) for b in blocks] + [-1] * (width - len(blocks))


@unittest.skipIf(torch is None, "torch not installed")
class RunnerWithPlanes(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_model import _pair
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _, self.args, _, self.eager = _pair()
        self.make = lambda planes=0: V41PagedRunner(self.eager, num_blocks=40, block_size=BS,
                                                    window_planes=planes)
        self.g = torch.Generator().manual_seed(17)
        self.dev = torch.device("cpu")

    def _call(self, r, rows, book=None):
        """``rows``: [(tokens, start, blocks)]. With a book, each row's step is
        booked and the plane table sent; returns each row's last logits."""
        toks, pos, sm, bts, pts = [], [], [], [], []
        width = max(len(b) for _, _, b in rows)
        for t, start, blocks in rows:
            n = t.numel()
            if book is not None:
                book.step(blocks, start, n)
            toks.append(t)
            pos.append(torch.arange(start, start + n))
            sm.append(torch.tensor([blocks[p // BS] * BS + p % BS for p in range(start, start + n)]))
            bts.append(torch.tensor(blocks + [-1] * (width - len(blocks)), dtype=torch.int32))
            if book is not None:
                pts.append(torch.tensor(book.row(blocks, width), dtype=torch.int32))
        d = self.dev
        kw = {"window_plane_table": torch.stack(pts).to(d)} if book is not None else {}
        lens = torch.tensor([x[0].numel() for x in rows])
        qsl = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lens, 0)])
        out = r(torch.cat([t.to(d) for t in toks]), torch.cat(pos).to(d),
                slot_mapping=torch.cat(sm).to(d), block_table=torch.stack(bts).to(d),
                query_start_loc=qsl.to(d), **kw)
        return out[(qsl[1:] - 1).to(d)]

    def _both(self, script):
        """Run ``script`` (a list of steps, each a list of rows or a callable that
        builds them from the previous logits) through both runners."""
        logs = []
        for planes in (0, PLANES):
            r, book, got = self.make(planes), (Book() if planes else None), []
            with torch.inference_mode():
                for step in script:
                    rows = step(got) if callable(step) else step
                    got.append(self._call(r, rows, book))
            logs.append(got)
        for k, (a, b) in enumerate(zip(*logs)):
            self.assertTrue(torch.equal(a, b), f"call {k}")
        return logs[1]

    def test_chunks_and_decodes_equal_the_token_slot_store(self):
        V = self.args.vocab_size
        a = torch.randint(0, V, (37,), generator=self.g)
        b = torch.randint(0, V, (20,), generator=self.g)
        A, B = [5, 9, 2, 7, 11, 13], [3, 12, 8, 14]
        script = [[(a[:21], 0, A)],          # ends inside block 2; blocks 0, 1 get no plane
                  [(a[21:], 21, A)],
                  [(b, 0, B)]]
        def decode(k):                        # A and B decode together, each its own argmax
            def rows(got):
                a_last, b_last = (got[1][0], got[2][0]) if k == 0 else (got[-1][0], got[-1][1])
                return [(a_last.argmax().view(1), 37 + k, A),
                        (b_last.argmax().view(1), 20 + k, B)]
            return rows
        self._both(script + [decode(k) for k in range(5)])

    def test_a_hit_starts_at_a_kept_plane(self):
        V = self.args.vocab_size
        a = torch.randint(0, V, (32,), generator=self.g)
        c = torch.cat([a, torch.randint(0, V, (5,), generator=self.g)])
        A, C = [5, 9, 2, 7], [5, 9, 2, 7, 20]           # C shares A's four blocks
        got = self._both([[(a, 0, A)], [(c[32:], 32, C)]])
        self.eager.reset_caches()
        with torch.inference_mode():
            want = self.eager(c.unsqueeze(0), 0)[0]
        self.assertTrue(torch.equal(got[1][0], want))

    def test_a_hit_whose_plane_was_evicted_starts_earlier(self):
        V = self.args.vocab_size
        a = torch.randint(0, V, (32,), generator=self.g)
        c = torch.cat([a, torch.randint(0, V, (5,), generator=self.g)])
        A, C = [5, 9, 2, 7], [5, 9, 2, 7, 20]
        r, book = self.make(PLANES), Book()
        with torch.inference_mode():
            self._call(r, [(a[:16], 0, A)], book)        # block 1 keeps a plane
            self._call(r, [(a[16:], 16, A)], book)       # block 3 keeps a plane
            del book.plane[7]                            # block 3's plane was evicted
            # The scheduler's rule: start at 16, whose last block (1) has its plane.
            got = self._call(r, [(c[16:], 16, C)], book)[0]
        self.eager.reset_caches()
        with torch.inference_mode():
            want = self.eager(c.unsqueeze(0), 0)[0]
        self.assertTrue(torch.equal(got, want))

    def test_the_table_must_match_the_runner(self):
        x = torch.randint(0, self.args.vocab_size, (4,), generator=self.g)
        common = dict(slot_mapping=torch.arange(4), block_table=torch.tensor([[0]], dtype=torch.int32),
                      query_start_loc=torch.tensor([0, 4]))
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError, "window planes"):
                self.make(PLANES)(x, torch.arange(4), **common)
            with self.assertRaisesRegex(ValueError, "window planes"):
                self.make(0)(x, torch.arange(4), window_plane_table=torch.tensor([[0]]), **common)
        with self.assertRaisesRegex(ValueError, "block_size == window"):
            from tnd.models.deepseek_v41_paged import V41PagedRunner
            V41PagedRunner(self.eager, num_blocks=4, block_size=16, window_planes=4)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "no CUDA")
class RunnerWithPlanesOnCuda(RunnerWithPlanes):
    """The same A/B with the model, the stores and the tables on a GPU."""

    def setUp(self):
        super().setUp()
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        self.eager = self.eager.cuda()
        self.dev = torch.device("cuda")
        self.make = lambda planes=0: V41PagedRunner(self.eager, num_blocks=40, block_size=BS,
                                                    window_planes=planes)

    def test_a_hit_starts_at_a_kept_plane(self):          # the eager comparison runs on CPU
        self.skipTest("covered on CPU")

    def test_a_hit_whose_plane_was_evicted_starts_earlier(self):
        self.skipTest("covered on CPU")

    def test_the_table_must_match_the_runner(self):
        self.skipTest("covered on CPU")


@unittest.skipIf(torch is None, "torch not installed")
class ServeModel(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_serve_wiring import _tiny
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_serve import V41ServeModel
        _, self.cfg, hasher = _tiny()
        self.model = V41ServeModel(V41Model(self.cfg, hasher, 1, 256, eager_caches=False))

    def test_sizes_without_the_window_and_the_plane_reserve(self):
        from tnd.models.deepseek_v41_budget import kv_bytes_per_token
        from tnd.models.deepseek_v41_window import V41WindowStore
        bs = self.cfg.window_size
        kv = kv_bytes_per_token(self.cfg, bs)
        self.assertEqual(self.model.prefill_reserve_bytes(4096), 0)
        full = self.model.kv_bytes_per_block(bs)
        self.model.set_window_planes(12)
        self.assertTrue(self.model.uses_window_planes)
        self.assertEqual(self.model.kv_bytes_per_block(bs),
                         -(-int((kv["total"] - kv["window"]) * bs * 1000) // 1000))
        self.assertLess(self.model.kv_bytes_per_block(bs), full)
        L = len(self.model.model.roles)
        self.assertEqual(self.model.prefill_reserve_bytes(4096),
                         (12 * bs + 1) * V41WindowStore.bytes_per_slot(L, self.cfg.head_dim))

    def test_planes_are_fixed_after_the_first_forward(self):
        self.model.set_window_planes(4)
        pool = types.SimpleNamespace(num_blocks=8, block_size=self.cfg.window_size)
        runner = self.model._runner_for(pool)
        self.assertEqual(runner.window_planes, 4)
        with self.assertRaises(RuntimeError):
            self.model.set_window_planes(8)

    def test_the_loader_reads_the_plane_count(self):
        from test_deepseek_v41_serve_wiring import _tiny, _write_checkpoint
        from test_deepseek_v41_weights import SyntheticCheckpoint
        from tnd.model_loader import load_model
        sc = SyntheticCheckpoint("test_from_a_mapping")
        sc.setUp()
        raw, _, hasher = _tiny()
        with tempfile.TemporaryDirectory() as d:
            _write_checkpoint(d, sc.ckpt, raw)
            env = {"TND_V41_SERVE": "1", "TND_WINDOW_PLANES": "12"}
            with mock.patch.dict(os.environ, env), \
                    mock.patch("tnd.models.deepseek_v41_serve.build_hasher", return_value=hasher):
                model, _ = load_model(d, dtype="auto", device="cpu")
        self.assertEqual(model.window_planes, 12)


@unittest.skipIf(torch is None, "torch not installed")
class ServeConfig(unittest.TestCase):
    def _args(self, d, block_size=None, seqs=16):
        return types.SimpleNamespace(model=d, model_revision=None, max_num_seqs=seqs,
                                     block_size=block_size)

    def test_the_pool_is_sized_and_published(self):
        from test_deepseek_v41_serve_wiring import _tiny
        from tnd.serve import _v41_window_planes
        raw, cfg, _ = _tiny()
        with tempfile.TemporaryDirectory() as d:
            import json
            with open(os.path.join(d, "config.json"), "w") as fh:
                json.dump(raw, fh)
            env = {"TND_V41_SERVE": "1"}
            with mock.patch.dict(os.environ, env):
                self.assertEqual(_v41_window_planes(self._args(d, cfg.window_size)), 0)
                self.assertNotIn("TND_WINDOW_PLANES", os.environ)
            env["TND_V41_WINDOW_PLANES"] = "1"
            with mock.patch.dict(os.environ, env):
                self.assertEqual(_v41_window_planes(self._args(d, cfg.window_size)), 4 * 16 + 32)
                self.assertEqual(os.environ["TND_WINDOW_PLANES"], "96")
                self.assertEqual(os.environ["TND_WINDOW_PLANE_TOKENS"], str(cfg.window_size))
            with mock.patch.dict(os.environ, dict(env, TND_V41_WINDOW_PLANES_CACHED="0")):
                self.assertEqual(_v41_window_planes(self._args(d, cfg.window_size)), 64)
            with mock.patch.dict(os.environ, env):
                with self.assertRaises(SystemExit):
                    _v41_window_planes(self._args(d, cfg.window_size * 2))


@unittest.skipIf(torch is None, "torch not installed")
class RunnerKwarg(unittest.TestCase):
    def test_only_a_model_that_uses_planes_gets_the_table(self):
        import numpy as np
        from tnd.model_runner import GenerationModelRunner
        r = GenerationModelRunner.__new__(GenerationModelRunner)
        r.device = torch.device("cpu")
        batch = {"window_plane_table": np.array([[3, -1], [4, 5], [9, 9]], dtype=np.int32)}
        r.model = types.SimpleNamespace()
        self.assertEqual(r._window_plane_kwarg(batch, 2), {})
        r.model = types.SimpleNamespace(uses_window_planes=True)
        got = r._window_plane_kwarg(batch, 2)["window_plane_table"]
        self.assertTrue(torch.equal(got, torch.tensor([[3, -1], [4, 5]], dtype=torch.int32)))
        self.assertEqual(r._window_plane_kwarg({}, 2), {})


if __name__ == "__main__":
    unittest.main()
