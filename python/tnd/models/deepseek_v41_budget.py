"""How many bytes one GPU holds for DeepSeek-V4.1, from TND's own module tree.

The weight bytes are not estimated. ``rank_weight_bytes`` builds TND's V4.1 tree
for one EP rank on PyTorch's ``meta`` device, which allocates nothing. It then
sums the bytes of every parameter and persistent buffer, grouped by what they
are. So the numbers follow the tree as it is: dense projections dequantised to
bf16 (2 bytes a value), or kept as FP8 bytes with 32x32 scales under
``dense_fp8``; routed experts kept as packed FP4; the Engram tables as FP8.

``kv_bytes_per_token`` does the same for the paged runner's arenas
(``deepseek_v41_paged.V41PagedRunner``), as they are allocated today.

``rank_budget`` puts the two together with the expert-parallel dispatcher's
buffers (``_ep_runner.ep_dispatcher_slab_bytes``, raw cudaMalloc that torch's
counters never show) and refuses a configuration whose weights do not fit.

Part of the V4.1-Flash 8x B300 placement work, Phase 1.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass

import torch

from tnd.models.deepseek_v41 import V41Config, layer_roles

__all__ = ["RankBudget", "kv_bytes_per_token", "v41_cache_spec", "rank_budget", "rank_weight_bytes",
           "runtime_reserve_bytes", "window_plane_pool_bytes"]

# What the engine's start-up memory measurement (`model_runner._measure_memory`) holds back
# besides the weights, the EP buffers and the KV pool. Measured on 4x B200, 2026-10-26:
# V4.1-Flash, EP4, --max-prefill-tokens 2048, --max-blocks-per-seq 256, decode and chunk graphs on
# (measured on 4x B200, 2026-10-26).
_GIB, _MIB = 1 << 30, 1 << 20
# The prefill transient: 2.96 GiB for 2,048 prompt rows = 0.28 GiB + 1.215 MiB a row, plus the
# 0.25 GiB the probe's line missed by.
PREFILL_LINE_BYTES = int(0.28 * _GIB)
PREFILL_ROW_BYTES = int(1.215 * _MIB)
PREFILL_MISS_BYTES = int(0.25 * _GIB)
# The decode graphs' pool: 1,178 MB for batch 128 at context <= 32,768. It grows with rows x
# context (the indexer's score rows), 281 bytes a row per token of context.
DECODE_GRAPH_BYTES_PER_ROW_TOKEN = 1178 * 10**6 / (128 * 32768)
# Everything else the engine holds after the load: CUDA context, NCCL and library workspaces,
# the allocator's cache and the graphs' static buffers. Measured: 139.9 GiB used after the load
# against 149.0 GB of weights and EP buffers (1.22 GB), plus 0.25 GB of graph buffers.
RUNTIME_BYTES = int(1.47e9)


def runtime_reserve_bytes(prefill_rows: int, *, decode_rows: int = 0, decode_ctx: int = 0,
                          chunk_rows: int = 0, chunk_decode_rows: int = 0,
                          chunk_ctx: int = 0) -> dict:
    """Bytes the engine holds back from the KV pool after the load, by line, plus ``"total"``.

    ``prefill_rows``: the most prompt rows one step carries (the probe's rows,
    `BaseModelRunner._probe_rows`). ``decode_rows`` x ``decode_ctx``: the largest decode graph
    (batch bucket, context bucket); 0 when the decode graphs are off. ``chunk_rows`` tokens of
    prompt plus ``chunk_decode_rows`` one-token rows at ``chunk_ctx``: the largest chunk graph;
    0 when they are off. A chunk graph holds the prefill transient of its chunk plus the decode
    rows packed with it. Each graph family has its own pool, sized by its largest graph.

    On 4x B200 the budget without these lines predicted 960,943 KV slots per rank; the engine
    measured 677,120 (-30%). With them it predicts within 0.5% of the measurement."""
    prefill = PREFILL_LINE_BYTES + PREFILL_ROW_BYTES * int(prefill_rows) + PREFILL_MISS_BYTES
    decode = DECODE_GRAPH_BYTES_PER_ROW_TOKEN * int(decode_rows) * int(decode_ctx)
    chunk = 0
    if chunk_rows > 0:
        chunk = (PREFILL_LINE_BYTES + PREFILL_ROW_BYTES * int(chunk_rows)
                 + DECODE_GRAPH_BYTES_PER_ROW_TOKEN * int(chunk_decode_rows) * int(chunk_ctx))
    out = {"prefill": int(prefill), "decode_graphs": int(decode), "chunk_graphs": int(chunk),
           "runtime": RUNTIME_BYTES}
    out["total"] = sum(out.values())
    return out

# Parameter-name fragments -> the budget line they belong to, first match wins.
_GROUPS = (
    ("ffn.experts_stacked", "routed_experts"),
    ("ffn.experts.", "routed_experts"),
    ("ffn.shared_experts", "shared_experts"),
    ("ffn.gate", "gates"),
    ("engram.embed", "engram_tables"),
    ("engram.", "engram_projections"),
    ("attn.compressor", "compressors"),
    ("attn.indexer", "indexers"),
    ("attn.", "attention"),
    ("hc_", "mhc"),
    ("embed.", "embed_head"),
    ("head.", "embed_head"),
)


@contextlib.contextmanager
def _ep_env(world: int, rank: int):
    keys = ("TND_EP_WORLD_SIZE", "TND_EP_RANK")
    old = {k: os.environ.get(k) for k in keys}
    os.environ["TND_EP_WORLD_SIZE"], os.environ["TND_EP_RANK"] = str(world), str(rank)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def rank_weight_bytes(cfg: V41Config, world: int = 1, rank: int = 0,
                      dense_fp8: bool = False) -> dict:
    """Bytes of one EP rank's weights, by budget line, plus ``"total"``.

    ``world > 1`` shards the routed experts (``world`` must divide the expert
    count) and the Engram tables' rows ``world`` ways, as an EP rank holds them.
    The DSpark draft stages are not in TND's tree yet and are not counted.
    """
    from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher
    from tnd.models.deepseek_v41_model import V41Model

    layout = EngramLayout.from_config(cfg)
    hasher = None
    if layout is not None:
        # The hasher's token map is the identity here: it only sizes buffers.
        hasher = NgramHasher(layout, list(range(cfg.vocab_size)), 0,
                             max(cfg.engram_compressed_vocab_size, 1))
    with _ep_env(world, rank), torch.device("meta"):
        tree = V41Model(cfg, hasher, max_batch_size=1, max_seq_len=cfg.window_size * 2,
                        stacked_experts=world > 1, engram_shard=(rank, world),
                        dense_fp8=dense_fp8)
    out: dict = {}
    named = list(tree.named_parameters()) + [
        (n, b) for n, b in tree.named_buffers() if not n.startswith("freqs_")]
    for name, t in named:
        group = next((g for frag, g in _GROUPS if frag in name), "norms_and_rest")
        out[group] = out.get(group, 0) + t.numel() * t.element_size()
    out["total"] = sum(out.values())
    return out


def v41_cache_spec(cfg: V41Config, *, window_planes: int = 0):
    """DeepSeek-V4.1's cache spec (`tnd.kv_spec`), as `V41PagedRunner` allocates
    it today:

    - ``window``: every layer's window K/V for every token slot, e4m3 values with
      one UE8M0 scale per 32 (`tnd.kv_spec.FP8_B32`, `V41WindowStore`); in the
      plane store, outside the blocks, under window planes;
    - ``entries_r{r}``: the compressed KV of the layers at ratio r, bf16. The
      reference stores it as FP4 with an e4m3 scale per 16 values
      (``fp4_act_quant(latent, 16, True, scale_dtype=float8_e4m3fn)``,
      `deepseek_v4_quant.fp4_act_quant_e4m3`); that format is plan-2026-11-17 S4;
    - ``pending_r{r}``: the open group's two fp32 rows of ``ratio - 1`` tokens;
    - ``index_keys_r{r}``: the indexer keys of the layers that own them, bf16;
    - ``token_ids``: one int64 per token slot."""
    from tnd.kv_spec import FP8_B32, FP32, INT64, CacheSpec, LaneSpec
    roles = [r for r in layer_roles(cfg) if not r.is_draft]
    lanes = [LaneSpec("window", len(roles), cfg.head_dim, format=FP8_B32,
                      space="planes" if window_planes else "blocks")]
    comp: dict = {}
    pend: dict = {}
    keys: dict = {}
    for r in roles:
        if r.kv_source:
            comp[r.ratio] = comp.get(r.ratio, 0) + 1
            if r.ratio > 1:
                pend[r.ratio] = pend.get(r.ratio, 0) + 1
        if r.index_source and r.index_keys_from == r.layer:
            keys[r.ratio] = keys.get(r.ratio, 0) + 1
    for ratio, n in sorted(comp.items()):
        lanes.append(LaneSpec(f"entries_r{ratio}", n, cfg.head_dim, ratio=ratio,
                              dtype=torch.bfloat16,
                              note="reference: fp4 e2m1, e4m3 scale per 16 (S4)"))
    for ratio, n in sorted(pend.items()):
        lanes.append(LaneSpec(f"pending_r{ratio}", n, cfg.head_dim, format=FP32, ratio=0,
                              fixed_entries=2 * (ratio - 1)))
    for ratio, n in sorted(keys.items()):
        lanes.append(LaneSpec(f"index_keys_r{ratio}", n, cfg.index_head_dim, ratio=ratio,
                              dtype=torch.bfloat16))
    lanes.append(LaneSpec("token_ids", 1, 1, format=INT64))
    return CacheSpec("v41", tuple(lanes), model_owned=True)


def kv_bytes_per_token(cfg: V41Config, block_size: int = 128) -> dict:
    """Bytes the paged runner's arenas hold per token slot, by arena, as allocated
    today (``V41PagedRunner``), plus ``"total"``.

    The window arena keeps every layer's window K/V for EVERY slot, although
    only a sequence's last ``sliding_window`` positions are ever read. That is
    the inherited V4 layout. It is most of the total. It is stored as FP8 with a
    scale byte per 32 values (``deepseek_v41_window.V41WindowStore``, lossless).
    """
    from tnd.models.deepseek_v41_window import V41WindowStore
    roles = [r for r in layer_roles(cfg) if not r.is_draft]
    window = V41WindowStore.bytes_per_slot(len(roles), cfg.head_dim)
    comp = keys = pend = 0.0
    for r in roles:
        if r.kv_source:
            comp += cfg.head_dim * 2 / r.ratio
            if r.ratio > 1:
                pend += 2 * (r.ratio - 1) * cfg.head_dim * 4 / block_size
        if r.index_source and r.index_keys_from == r.layer:
            keys += cfg.index_head_dim * 2 / r.ratio
    out = {"window": window, "compressed": comp, "index_keys": keys,
           "pending_groups": pend, "token_ids": 8}
    out["total"] = sum(out.values())
    return out


@dataclass(frozen=True)
class RankBudget:
    """One GPU's memory, in bytes."""

    usable: int
    weights: int
    ep_buffers: int
    reserve: int
    kv: int                 # what is left for the KV arenas
    kv_tokens: int          # token slots that fit, at kv_bytes_per_token
    by_line: dict
    plane_pool: int = 0     # window-plane pool, held back before the KV arenas
    host: int = 0           # Engram table bytes held in host memory (engram_offload)


def window_plane_pool_bytes(cfg: V41Config, window_planes: int) -> int:
    """Bytes of the window-plane pool for ``window_planes`` planes. The same
    arithmetic as ``V41ServeModel.prefill_reserve_bytes``."""
    from tnd.models.deepseek_v41_window import V41WindowStore
    roles = [r for r in layer_roles(cfg) if not r.is_draft]
    slots = int(window_planes) * cfg.window_size + 1
    return slots * V41WindowStore.bytes_per_slot(len(roles), cfg.head_dim)


def rank_budget(cfg: V41Config, world: int, usable_bytes: int, *, rank: int = 0,
                max_tokens: int = 8192, reserve_bytes: int = 20 * 10**9,
                block_size: int = 128, window_planes: int = 0,
                engram_offload: bool = False, dense_fp8: bool = False) -> RankBudget:
    """This rank's budget. ``max_tokens`` bounds the tokens of one step (it sizes
    the EP buffers). ``reserve_bytes`` covers activations, CUDA graphs and the
    runtime's own memory (serve passes `runtime_reserve_bytes`).

    ``window_planes > 0`` moves the window K/V out of every token slot and into
    a plane pool: the pool is held back first, and a token slot then costs the
    total without the window.

    ``engram_offload`` keeps the Engram tables in host memory
    (``EngramTable(offload=True)``): their bytes move from the GPU's weights to ``host``.
    At EP2 that is 101 GB of a rank's 263.8 GB.

    Raises ``ValueError`` when the weights, buffers, reserve and plane pool leave
    no room for the KV arenas, before anything is loaded.
    """
    from tnd._ep_runner import ep_dispatcher_slab_bytes

    w = rank_weight_bytes(cfg, world, rank, dense_fp8=dense_fp8)
    host = w.get("engram_tables", 0) if engram_offload else 0
    gpu_weights = w["total"] - host
    ep = ep_dispatcher_slab_bytes(world, cfg.n_activated_experts, cfg.dim,
                                  max_tokens) if world > 1 else 0
    pool = window_plane_pool_bytes(cfg, window_planes) if window_planes else 0
    kv = int(usable_bytes) - gpu_weights - ep - int(reserve_bytes) - pool
    if kv <= 0:
        raise ValueError(
            f"DeepSeek-V4.1 does not fit at EP world {world}: weights "
            f"{gpu_weights / 1e9:.1f} GB{' (Engram in host memory)' if host else ''} + EP buffers {ep / 1e9:.1f} GB + reserve "
            f"{reserve_bytes / 1e9:.1f} GB + window planes {pool / 1e9:.1f} GB "
            f"> usable {usable_bytes / 1e9:.1f} GB per GPU")
    parts = kv_bytes_per_token(cfg, block_size)
    per_tok = parts["total"] - (parts["window"] if window_planes else 0)
    return RankBudget(int(usable_bytes), gpu_weights, ep, int(reserve_bytes), kv,
                      int(kv // per_tok), w, pool, host)
