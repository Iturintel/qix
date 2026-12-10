"""The CUDA case of the detached async host-tier restore-ahead tests (`test_host_tier_restore_ahead.py`,
a core-set file that must run whole on CPU). Skips with no GPU."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))

from tnd.kv_host_tier import KVHostTier, PoolTensor  # noqa: E402


def _i32(*vals):
    return np.array(vals, dtype=np.int32)


@pytest.mark.parametrize("ce_mode", ["1", "0"])
def test_async_restore_worker_inference_mode_cuda(monkeypatch, ce_mode):
    """Real CUDA regression test for background-thread restore into inference-mode
    GPU KV tensors under both CE-DMA (CE=1) and SM-mapped (CE=0) modes."""
    monkeypatch.setenv("TND_KV_HOST_RESTORE_AHEAD_CE", ce_mode)
    dev = torch.device("cuda", 0)
    with torch.inference_mode():
        kv_pool = torch.randn((2, 2, 16, 4, 8), dtype=torch.bfloat16, device=dev)
        plane_pool = torch.randn((2, 8, 4, 8), dtype=torch.bfloat16, device=dev)
    assert kv_pool.is_inference()
    kv_ref = kv_pool.clone()
    plane_ref = plane_pool.clone()

    tier = KVHostTier(
        {
            "blocks": [PoolTensor("kv", lambda: kv_pool, axis=2)],
            "planes": [PoolTensor("win", lambda: plane_pool, axis=1)],
        },
        {"blocks": 16, "planes": 8},
        max_copy_per_step=4,
        pin_host=True,
        pin_policy="start",
        device=dev,
    )
    try:
        tier.run_step({
            "spill_blocks": _i32(0, 1, 2, 3, 4, 5),
            "spill_slots": _i32(0, 1, 2, 3, 4, 5),
            "spill_planes": _i32(0, 1, 2),
            "spill_plane_slots": _i32(0, 1, 2),
        })
        torch.cuda.synchronize(dev)
        with torch.inference_mode():
            kv_pool[:, :, 8:14].zero_()
            plane_pool[:, 4:7].zero_()
        torch.cuda.synchronize(dev)

        tier.enqueue_restore(
            302,
            _i32(0, 1, 2, 3, 4, 5),
            _i32(8, 9, 10, 11, 12, 13),
            _i32(0, 1, 2),
            _i32(4, 5, 6),
            prereq={"spill_blocks": _i32(6), "spill_slots": _i32(6)},
        )
        tier._restore_queue.join()
        done: list[int] = []
        for _ in range(500):
            done = tier.poll_completed_restores()
            if done:
                break
            torch.cuda.synchronize(dev)
        assert done == [302]
        torch.cuda.synchronize(dev)
        assert torch.equal(kv_pool[:, :, 8:14], kv_ref[:, :, 0:6])
        assert torch.equal(plane_pool[:, 4:7], plane_ref[:, 0:3])
    finally:
        tier.close()
