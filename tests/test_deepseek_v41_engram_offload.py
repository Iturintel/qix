"""DeepSeek-V4.1 Engram tables in host memory (``TND_V41_ENGRAM_OFFLOAD=1``).

Engram is 202.7 GB of V4.1-Flash's weights. At EP2 a rank holds 263.8 GB, more than a
B300, so 2xB300 was refused. vLLM serves V4.1 with the tables in host memory
(``--engram-config '{"cpu_offload":true}'``, pinned + UVA). TND's offload keeps the table
on the host and gathers only the rows a lookup reads; the dequantisation is exact.

Pinned (CPU):
1. A host table's lookup equals a device table's, bit for bit, and so does an owner's
   ``read_rows``.
2. Moving the module leaves an offloaded table on the host; ``to_empty`` from meta
   materialises it there; a device table moves.
3. A whole V4.1 model with offloaded tables gives the same logits as without, eager and
   through the paged runner.
4. The budget moves the tables' bytes from the GPU to the host: EP2 on a B300 fits with
   offload and is refused without it. ``tnd.serve`` refuses a node whose free memory
   cannot hold every rank's rows.

    PYTHONPATH=python python3.11 -m pytest tests/test_deepseek_v41_engram_offload.py -v
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

_FIX = os.path.join(_HERE, "fixtures", "deepseek_v41", "config.json")
GIB = 2 ** 30
B300 = int(267.69 * GIB)


def _filled(table, g):
    with torch.no_grad():
        table.weight.copy_((torch.randn(table.weight.shape, generator=g) * 3).to(torch.float8_e4m3fn))
        table.scale.copy_(torch.randint(120, 130, table.scale.shape, generator=g)
                          .to(torch.uint8).view(torch.float8_e8m0fnu))
    return table


@unittest.skipIf(torch is None, "torch not installed")
class Table(unittest.TestCase):
    def _pair(self):
        from tnd.models.deepseek_v41_layers import EngramTable
        dev = _filled(EngramTable(100, 64, shard=(1, 3)), torch.Generator().manual_seed(4))
        host = EngramTable(100, 64, shard=(1, 3), offload=True)
        host.load_state_dict(dev.state_dict())
        return dev, host

    def test_lookups_and_owner_reads_are_equal(self):
        dev, host = self._pair()
        ids = torch.randint(0, 100, (5, 7, 4), generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(host(ids), dev(ids)))
        local = torch.randint(0, dev.part, (11,), generator=torch.Generator().manual_seed(2))
        self.assertTrue(torch.equal(host.read_rows(local), dev.read_rows(local)))

    def test_a_move_leaves_the_rows_on_the_host(self):
        dev, host = self._pair()
        host.to("meta")
        dev.to("meta")
        self.assertEqual((host.weight.device.type, host.scale.device.type), ("cpu", "cpu"))
        self.assertEqual(dev.weight.device.type, "meta")

    def test_to_empty_from_meta_lands_on_the_host(self):
        from tnd.models.deepseek_v41_layers import EngramTable
        with torch.device("meta"):
            t = EngramTable(100, 64, offload=True)
        t.to_empty(device="cpu")
        self.assertEqual(t.weight.device.type, "cpu")
        self.assertFalse(t.weight.is_meta)
        self.assertEqual(t.lookup_device.type, "cpu")


@unittest.skipIf(torch is None, "torch not installed")
class WholeModel(unittest.TestCase):
    def test_offloaded_model_gives_the_same_logits(self):
        from deepseek_v41_reference import tiny_hf_config, tiny_reference
        from tnd.models.deepseek_v41 import V41Config
        from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
        from tnd.models.deepseek_v41_model import V41Model
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        _model, args, tr = tiny_reference()
        cfg = V41Config.from_dict(tiny_hf_config())
        hasher = NgramHasher(EngramLayout.from_config(cfg), list(range(args.vocab_size)),
                             args.engram_pad_id, args.engram_compressed_vocab_size)
        models = []
        for off in (False, True):
            m = V41Model(cfg, hasher, args.max_batch_size, args.max_seq_len, engram_offload=off)
            m.load_state_dict(tr.state_dict(), strict=False)
            models.append(m)
        self.assertTrue(any(blk.engram is not None and blk.engram.embed.offload
                            for blk in models[1].layers))
        x = torch.randint(0, args.vocab_size, (1, 20), generator=torch.Generator().manual_seed(3))
        with torch.inference_mode():
            eager = [m(x, 0) for m in models]
        self.assertTrue(torch.equal(eager[0], eager[1]))
        bt = torch.tensor([[4, 9]], dtype=torch.int32)
        sm = torch.tensor([int(bt[0][p // 16]) * 16 + p % 16 for p in range(20)])
        with torch.inference_mode():
            paged = [V41PagedRunner(m, num_blocks=16, block_size=16)(
                x[0], torch.arange(20), slot_mapping=sm, block_table=bt,
                query_start_loc=torch.tensor([0, 20])) for m in models]
        self.assertTrue(torch.equal(paged[0], paged[1]))


@unittest.skipIf(torch is None, "torch not installed")
class Budget(unittest.TestCase):
    def _cfg(self):
        from tnd.models.deepseek_v41 import V41Config
        with open(_FIX) as fh:
            return V41Config.from_dict(json.load(fh))

    def test_ep2_on_b300_fits_only_with_the_tables_on_the_host(self):
        from tnd.models.deepseek_v41_budget import rank_budget, rank_weight_bytes
        cfg = self._cfg()
        with self.assertRaisesRegex(ValueError, "does not fit at EP world 2"):
            rank_budget(cfg, 2, int(B300 * 0.90), reserve_bytes=3 * 10 ** 9)
        b = rank_budget(cfg, 2, int(B300 * 0.90), reserve_bytes=3 * 10 ** 9, engram_offload=True)
        w = rank_weight_bytes(cfg, 2)
        self.assertEqual(b.host, w["engram_tables"])
        self.assertEqual(b.weights, w["total"] - w["engram_tables"])
        self.assertGreater(b.kv_tokens, 2_000_000)

    def test_serve_refuses_a_node_without_the_host_memory(self):
        serve = __import__("tnd.serve", fromlist=["_v41_check_fit"])
        with open(_FIX) as fh:
            raw = json.load(fh)
        args = argparse.Namespace(model="v41", model_revision=None, gpu_memory_utilization=0.90,
                                  block_size=128, max_num_batched_tokens=8192, max_num_seqs=128)
        env = {"TND_V41_SERVE": "1", "TND_EP_WORLD_SIZE": "2", "TND_V41_ENGRAM_OFFLOAD": "1"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(serve, "_read_config_json", lambda m, r=None: raw):
            os.environ.pop("TND_V41_FIT_CHECK", None)
            os.environ.pop("TND_WINDOW_PLANES", None)
            b = serve._v41_check_fit(args, total_bytes=B300, host_bytes=1000 * 10 ** 9)
            self.assertGreater(b.host, 100 * 10 ** 9)
            with self.assertRaisesRegex(SystemExit, "of host memory"):
                serve._v41_check_fit(args, total_bytes=B300, host_bytes=150 * 10 ** 9)


if __name__ == "__main__":
    unittest.main()
