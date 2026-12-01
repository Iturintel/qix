"""P0 of plan-2026-10-26: the TP=1 / TP=N census comparison, torch-free."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.models.deepseek_v4_census_compare import (  # noqa: E402
    compare, format_table, region_ms, undivided_share, verdict)


def _census(regions: dict[str, float], total: float, launches: int = 100) -> dict:
    kernels = [{"kernel": f"[region] {k}", "calls": 43, "cuda_ms": v} for k, v in regions.items()]
    kernels.append({"kernel": "nvjet_sm100_x", "calls": 10, "cuda_ms": 1.0})   # a plain kernel: not a region
    return {"kernels": kernels, "device_cuda_ms": total, "device_launches": launches}


def test_region_ms_reads_regions_and_total_only():
    c = _census({"moe: routed experts": 60.0, "nccl": 5.0}, 200.0)
    got = region_ms(c)
    assert got == {"moe: routed experts": (43, 60.0), "nccl": (43, 5.0), "total": (100, 200.0)}


def test_verdicts_at_world_4():
    assert verdict(0.25, 4) == "divided"
    assert verdict(0.31, 4) == "divided"          # within the 25 % tolerance of 1/4
    assert verdict(0.5, 4) == "partly divided"
    assert verdict(0.9, 4) == "replicated"
    assert verdict(1.2, 4) == "replicated"
    assert verdict(1.4, 4) == "worse under TP"
    assert verdict(None, 4) == "no TP=1 time"


def test_compare_sorts_by_tpn_ms_and_puts_total_last():
    tp1 = _census({"moe: routed experts": 240.0, "attn: o path": 40.0, "indexer: topk": 20.0}, 400.0)
    tpn = _census({"moe: routed experts": 60.0, "attn: o path": 38.0, "indexer: topk": 5.0, "nccl": 30.0}, 160.0)
    rows = compare(tp1, tpn, world=4)
    assert [r["region"] for r in rows] == ["moe: routed experts", "attn: o path", "nccl", "indexer: topk", "total"]
    by = {r["region"]: r for r in rows}
    assert by["moe: routed experts"]["verdict"] == "divided"
    assert by["attn: o path"]["verdict"] == "replicated"
    assert by["nccl"]["verdict"] == "no TP=1 time" and by["nccl"]["ratio"] is None
    assert by["total"]["ratio"] == 0.4 and by["total"]["verdict"] == "partly divided"
    # the undivided share: o path 38 + nccl 30 of the 160 ms step
    assert abs(undivided_share(rows, 4) - 68 / 160) < 1e-9
    table = format_table(rows, 4)
    assert table.splitlines()[0].startswith("| region | ms at TP=1 | ms at TP=4 |")
    assert "| nccl | 0.00 | 30.00 | - |" in table
