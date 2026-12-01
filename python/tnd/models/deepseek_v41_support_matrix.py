"""Which (GPU, EP world) layouts DeepSeek-V4.1-Flash boots on, and how many KV tokens each holds.

Every cell is ``deepseek_v41_budget.rank_budget``: the weights come from TND's own tree on the
meta device, the EP buffers from ``_ep_runner.ep_dispatcher_slab_bytes``, and the KV bytes are
what is left. Nothing here is measured on a GPU. The reserve is the KV sizer's own headroom
(``config._auto_safety_headroom_bytes``), the bytes ``tnd.serve`` subtracts after the load, so a
cell predicts the pool the sizer will build. V4.1's real activation peak is unmeasured; pass
``--reserve-gb 20`` to see the conservative case.

    PYTHONPATH=python python3 -m tnd.models.deepseek_v41_support_matrix --config <config.json>

Part of the V4.1 DEP4 bring-up.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Optional, Sequence

GIB = 2 ** 30

# GPU totals. B200's total is listed twice because the repo's GPU table says 180 GB
# (scripts/providers/bench_plan_core.py) and NVIDIA's spec is 192 GB; `mem_get_info` on the
# first node decides which row applies. B300's 267.69 GiB is the total a B300 node reported.
GPUS = (
    ("B200 (180 GB)", 180 * 10 ** 9),
    ("B200 (192 GB)", 192 * 10 ** 9),
    ("B300 (267.7 GiB)", int(267.69 * GIB)),
)
WORLDS = (2, 4, 8)
UTILS = (0.85, 0.90, 0.95)
MAX_TOKENS = (8192, 2048)
# The serve default: 6 planes per running row (4 running + 2 cached), 128 running rows.
DEFAULT_MAX_NUM_SEQS = 128
PLANES_PER_SEQ = 6
# V4.1's context is 1,048,576 tokens, so the default max_blocks_per_seq is 8,192 blocks of 128.
DEFAULT_MAX_BLOCKS_PER_SEQ = 8192


@dataclass(frozen=True)
class Cell:
    gpu: str
    world: int
    util: float
    max_tokens: int
    planes: int
    kv_gb: Optional[float]      # None = refused
    kv_tokens: Optional[int]
    engram_host: bool = False   # Engram tables in host memory (TND_V41_ENGRAM_OFFLOAD=1)


def support_matrix(cfg, *, gpus=GPUS, worlds: Sequence[int] = WORLDS,
                   utils: Sequence[float] = UTILS,
                   max_tokens: Sequence[int] = MAX_TOKENS,
                   max_num_seqs: int = DEFAULT_MAX_NUM_SEQS,
                   reserve_bytes: Optional[int] = None) -> list[Cell]:
    """One ``Cell`` per (GPU, world, util, max_tokens, planes off/on, Engram on GPU / in host
    memory). ``reserve_bytes`` None means the sizer's headroom for that ``max_tokens``."""
    from tnd.config import _auto_safety_headroom_bytes
    from tnd.models.deepseek_v41_budget import rank_budget

    cells = []
    for name, total in gpus:
        for world in worlds:
            for util in utils:
                for mt in max_tokens:
                    reserve = reserve_bytes if reserve_bytes is not None else \
                        _auto_safety_headroom_bytes(max_num_seqs, DEFAULT_MAX_BLOCKS_PER_SEQ, mt)
                    for planes in (0, PLANES_PER_SEQ * max_num_seqs):
                        for host in (False, True):
                            try:
                                b = rank_budget(cfg, world, int(total * util), max_tokens=mt,
                                                reserve_bytes=reserve, window_planes=planes,
                                                engram_offload=host)
                                cells.append(Cell(name, world, util, mt, planes,
                                                  b.kv / 1e9, b.kv_tokens, host))
                            except ValueError:
                                cells.append(Cell(name, world, util, mt, planes, None, None, host))
    return cells


def render_markdown(cells: Sequence[Cell]) -> str:
    """A Markdown table, one row per cell. A refused layout reads ``refused``."""
    lines = ["| GPU | EP world | util | max_num_batched_tokens | window planes | Engram | KV GB | KV token slots |",
             "|---|---:|---:|---:|---:|---|---:|---:|"]
    for c in cells:
        kv = "refused" if c.kv_gb is None else f"{c.kv_gb:.1f}"
        tok = "refused" if c.kv_tokens is None else f"{c.kv_tokens:,}"
        lines.append(f"| {c.gpu} | {c.world} | {c.util:.2f} | {c.max_tokens} | "
                     f"{c.planes or 'off'} | {'host' if c.engram_host else 'GPU'} | {kv} | {tok} |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="DeepSeek-V4.1 config.json")
    ap.add_argument("--max-num-seqs", type=int, default=DEFAULT_MAX_NUM_SEQS)
    ap.add_argument("--reserve-gb", type=float, default=None,
                    help="fixed reserve per GPU instead of the sizer's headroom")
    ns = ap.parse_args(argv)
    from tnd.models.deepseek_v41 import V41Config
    with open(ns.config) as fh:
        cfg = V41Config.from_dict(json.load(fh))
    reserve = None if ns.reserve_gb is None else int(ns.reserve_gb * 10 ** 9)
    print(render_markdown(support_matrix(cfg, max_num_seqs=ns.max_num_seqs,
                                         reserve_bytes=reserve)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
