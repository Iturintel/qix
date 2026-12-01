"""Chunk 2+ on the prefill road reads the device back at most once per chunk.

On a B300 (2026-10-12, integrate/v4-long-prompt) one 2,048-token chunk made
711 device->host syncs: bounds checks that read ``x.max()``, 0-d tensor indices
(PyTorch turns them into Python ints), ``torch.tensor(list, device=cuda)``
copies, and per-layer addressing. Each sync drains the GPU queue, so the CPU
could not run ahead and the step cost CPU + GPU instead of max(CPU, GPU).

The fix builds the chunk's addressing once per chunk and checks every bound on
host ints. What is left is the indexer lane's key-coverage refusal, once per
chunk. This test counts every tensor->Python read made inside
`V4Attention._chunk_attend` (the compressor feed included) and requires the
count not to grow with the number of layers.

Not covered: a chunk shorter than one window of its ratio (a prompt's tail
or a cache-hit suffix under 128 tokens on the ratio-128 layers) takes the
serial feed (`_feed_chunk_serial`), which still reads block ids per block.

CPU only. A host->device `torch.tensor(..., device=cuda)` copy cannot be seen
here; the GPU sync-debug probe covers it.
"""
from __future__ import annotations

import contextlib
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import test_v4_chunk_prefill_road as road  # noqa: E402
from tnd.models.deepseek_v4_attention import V4Attention  # noqa: E402

_READS = ["item", "tolist", "__int__", "__bool__", "__float__", "__index__"]


@contextlib.contextmanager
def count_reads_in_chunk_attend():
    """Count tensor->Python reads made while `_chunk_attend` runs."""
    saved = {n: getattr(torch.Tensor, n) for n in _READS}
    counts = {"reads": 0, "calls": 0}
    inside = {"on": False}

    def counted(name):
        real = saved[name]

        def f(self, *a, **k):
            if inside["on"]:
                counts["reads"] += 1
            return real(self, *a, **k)
        return f

    real_attend = V4Attention._chunk_attend

    def attend(self, *a, **k):
        counts["calls"] += 1
        inside["on"] = True
        try:
            return real_attend(self, *a, **k)
        finally:
            inside["on"] = False

    for n in _READS:
        setattr(torch.Tensor, n, counted(n))
    try:
        with mock.patch.object(V4Attention, "_chunk_attend", attend):
            yield counts
    finally:
        for n, fn in saved.items():
            setattr(torch.Tensor, n, fn)


class ChunkRoadHostReadsTest(unittest.TestCase):

    def test_reads_per_chunk_do_not_scale_with_layers(self):
        torch.manual_seed(1)
        tokens = torch.randint(0, road.VOCAB, (road.N_TOK,)).tolist()
        m = road._model()
        road._forward(m, tokens[:97], 0)                      # chunk 1
        with count_reads_in_chunk_attend() as c:
            # chunk 2: aligned to nothing, and longer than one ratio-128 window,
            # so every arena takes the batched feed (a chunk shorter than its
            # ratio takes the serial feed, which still reads block ids per block)
            road._forward(m, tokens[97:257], 97)
        n_layers = c["calls"]
        self.assertEqual(n_layers, len(m.stack.blocks), "every layer takes the chunk road")
        # one key-coverage check per selecting ratio, nothing per layer
        self.assertLessEqual(
            c["reads"], 1,
            f"{c['reads']} device->host reads across {n_layers} layers of one chunk; "
            f"the chunk road must build its addressing once per chunk and check "
            f"bounds on host ints")


if __name__ == "__main__":
    unittest.main()
