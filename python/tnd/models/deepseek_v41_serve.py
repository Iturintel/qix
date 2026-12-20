"""DeepSeek-V4.1-Flash in the serving path, behind ``TND_V41_SERVE=1``.

Part of V4.1 serving, Phase B.

transformers does not know ``deepseek_v41``, and V4.1's weights load through
TND's own loader (FP8 32x32 and packed FP4 dequantised, Engram tables kept FP8),
so V4.1 takes its own branch of ``tnd.model_loader.load_model``:

* ``hf_config_for`` builds the Hugging Face config object the server reads
  (layers, heads, vocabulary, context window, EOS) from ``V41Config``. It carries
  no top-level ``compress_ratios``, so the V4 cache path does not claim it.
* ``load_v41_for_serving`` builds ``V41Model`` on the meta device, gives it
  storage, recomputes the RoPE tables, and loads the checkpoint strictly (an
  unfilled parameter raises).
* ``V41ServeModel`` is what the model runner calls. It reports its KV bytes per
  block (so the runner sizes the pool and hands it an arena-owned cache), and
  builds ``V41PagedRunner`` over that pool on its first forward.

Under expert parallelism (``TND_EP_WORLD_SIZE`` > 1, DEP) each rank loads its
share of the routed experts and its row shard of every Engram table. The runner's
EP hook (``attach_ep_dispatcher``) attaches the dispatcher to the MoE layers and
gives each Engram table a ``RowShardExchange`` over the same NCCL group
(``tnd.models.row_exchange``; placement plan Phase 2).

Decode CUDA graphs (``deepseek_v41_graphs``, plan-2026-10-19 step D): the model
runner's own decode graphs serve contexts up to ``graph_ctx_limit`` (the smallest
context bucket); ``capture_select_graphs`` captures the model's own bank for the
buckets above it, at load, in one order on every EP rank. ``supports_cuda_graph``
says when the step can be captured at all (the decode road, stacked experts, no
window planes, no profiler).

Not here yet, and refused by name rather than served wrong:
* speculative verify rows: DSpark plan D2.
"""
from __future__ import annotations

import logging
import math
import os
from typing import Any, Mapping

import torch
from torch import nn

from tnd.models.deepseek_v41 import V41Config, serve_enabled
from tnd.models.deepseek_v41_budget import kv_bytes_per_token
from tnd.models.deepseek_v41_engram import EngramLayout, NgramHasher, compressed_token_map

logger = logging.getLogger(__name__)

_DEFAULT_MAX_POSITIONS = 4096


def _text(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    t = raw.get("text_config")
    return t if isinstance(t, Mapping) else raw


def max_positions(raw: Mapping[str, Any]) -> int:
    """The context window: ``max_position_embeddings``, else the YaRN-extended
    original window (``original_max_position_embeddings x factor``)."""
    text = _text(raw)
    mpe = text.get("max_position_embeddings") or raw.get("max_position_embeddings")
    if mpe:
        return int(mpe)
    rope = text.get("rope_scaling") or {}
    if isinstance(rope, Mapping) and rope.get("original_max_position_embeddings"):
        return int(rope["original_max_position_embeddings"] * (rope.get("factor") or 1))
    return _DEFAULT_MAX_POSITIONS


def hf_config_for(raw: Mapping[str, Any], name_or_path: str = ""):
    """A Hugging Face ``PretrainedConfig`` for the server, from a V4.1 ``config.json``.

    It names V4.1 (``model_type``, ``architectures``) and carries the fields the
    model runner and the server read. The parsed ``V41Config`` rides along as
    ``.v41``. ``compress_ratios`` is deliberately absent at the top level: its
    presence routes a model to the V4 KV cache (``kv_cache.v4_ratios_sliced``).
    """
    from transformers import PretrainedConfig
    cfg = V41Config.from_dict(raw)
    text = _text(raw)
    hf = PretrainedConfig(
        architectures=["DeepseekV41ForCausalLM"],
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.dim,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.num_key_value_heads or 1,
        head_dim=cfg.head_dim,
        max_position_embeddings=max_positions(raw),
        bos_token_id=text.get("bos_token_id", raw.get("bos_token_id")),
        eos_token_id=text.get("eos_token_id", raw.get("eos_token_id")),
        tie_word_embeddings=False,
    )
    hf.model_type = "deepseek_v41"
    hf._name_or_path = name_or_path
    hf.v41 = cfg
    return hf


def build_hasher(cfg: V41Config, tokenizer_dir: str, device: Any = None) -> NgramHasher | None:
    """Engram's n-gram hasher. Its token map comes from the checkpoint's own
    tokenizer (``compressed_token_map``); the compressed vocabulary it yields must
    equal the config's, because every hash multiplier is derived from it."""
    if not cfg.engram_layer_ids:
        return None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    token_map, size = compressed_token_map(tok.backend_tokenizer, len(tok))
    if size != cfg.engram_compressed_vocab_size:
        raise ValueError(
            f"{tokenizer_dir}: the tokenizer compresses to {size} ids, the config says "
            f"engram_compressed_vocab_size={cfg.engram_compressed_vocab_size}; Engram's "
            "hash multipliers would not match the checkpoint's tables")
    return NgramHasher(EngramLayout.from_config(cfg), token_map, cfg.engram_pad_id, size,
                       device=device)


class V41ServeModel(nn.Module):
    """The model the runner calls: ``V41Model`` plus the paged runner over the
    server's block pool. See the module docstring for what it refuses."""

    # The paged runner runs prompt chunks and cached-prefix suffixes itself
    # (model_runner skips its own context-prefill path), and its arenas hold
    # everything a suffix needs: serve.py enables chunked prefill and prefix
    # caching for it.
    handles_context_prefill = True
    paged_context_prefill = True
    # The runner counts a step this model serves eagerly only when the model does
    # not: the bank records its replays and the reason for each eager step.
    records_graph_hits = True
    # `forward(sample_indices=...)` returns one row per request (no verify rows on
    # V4.1), so the paged runner's output is [num_reqs, vocab] fp32, not [T, vocab].
    takes_sample_indices = True

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self._runner = None
        self._ep_plan = None
        self._graph_buckets: list = []
        self._ep_bound = 0
        # Window planes.
        # 0 = the window K/V lives in every token slot (C0). serve.py sets P > 0
        # before the KV pool is sized; the C++ engine then sends a plane table.
        self.window_planes = 0
        self.uses_window_planes = False

    # ---- decode CUDA graphs: the model runner's contract ---------------------------
    @property
    def supports_cuda_graph(self) -> bool:
        """May a decode step of this model be captured? The decode road (the
        reference road reads the GPU per row), every MoE stacked (the per-expert
        path counts experts on the host), no window planes (the runner's capture
        carries no plane table), no phase profiler (it syncs per forward)."""
        from tnd.models.deepseek_v41_graphs import graphs_on
        from tnd.models.deepseek_v41_paged import _decode_road
        from tnd.models.deepseek_v41_profile import enabled as profiling
        return (graphs_on() and _decode_road() == "fast" and not self.window_planes
                and not profiling()
                and all(getattr(blk.ffn, "stacked", False) for blk in self.model.layers))

    @property
    def graph_ctx_limit(self) -> int:
        """Longest context the model runner's own decode graph serves: the smallest
        context bucket, the width `V41PagedRunner._decode_at` takes when the runner
        captures with ``max_seq_len=0``."""
        from tnd.models.deepseek_v41_graphs import ctx_buckets
        return ctx_buckets()[0]

    def cuda_graph_ok(self, max_seq_len: int) -> bool:
        """May THIS decode step replay the model runner's own graph? Past the limit
        the step comes to `forward` eagerly and the model's bank replays it."""
        return self.supports_cuda_graph and int(max_seq_len) <= self.graph_ctx_limit

    def prepare_for_graph_capture(self, buckets) -> None:
        """The runner's batch buckets, which the model's bank keys on too."""
        self._graph_buckets = sorted({int(b) for b in buckets})

    def captured_decode_buckets(self) -> list:
        """The batch buckets the model's bank captured, one sorted list per context bucket;
        [] before `capture_select_graphs`. Under EP a step replays only at exactly
        ``T_group`` rows (`V41DecodeGraphs.select`), so the serve path keeps the convoy's
        buckets to the ones every list holds (`tnd.serve.export_convoy_buckets`)."""
        graphs = getattr(getattr(self._runner, "graphs", None), "_graphs", None)
        if not graphs:
            return []
        per: dict = {}
        for key in graphs:
            per.setdefault(int(key[1]), set()).add(int(key[0]))
        return [sorted(v) for _, v in sorted(per.items())]

    def capture_select_graphs(self) -> None:
        """Capture the model's decode graphs now, at load (every key of
        `V41DecodeGraphs.keys`, in that order on every rank). The runner calls this
        after its own capture; the first forward (the memory probe's) has bound
        the arenas and recorded the block table's shape by then."""
        from tnd.models.deepseek_v41_graphs import V41DecodeGraphs, ctx_buckets
        if not self.supports_cuda_graph:
            return
        r = self._runner
        why = None
        if r is None:
            why = "the arenas are not bound yet (no forward has run)"
        elif r._bt_like is None:
            why = "no forward with a block table has run yet"
        elif not self._graph_buckets:
            why = "the runner gave no batch buckets (prepare_for_graph_capture)"
        if why is not None:
            logger.warning("DeepSeek-V4.1 decode graphs NOT captured at load: %s; decode past "
                           "%d tokens of context runs eager", why, self.graph_ctx_limit)
            return
        cols, bt_dtype = r._bt_like
        g = V41DecodeGraphs(r, self._graph_buckets, ctx_buckets())
        like = torch.empty((1, cols), dtype=bt_dtype, device=r.tokens.device)
        g.capture_all(g.keys(cols, r.block_size), like)
        r.graphs = g
        # Chunk graphs: the prompt-reading rank's prefill-bearing convoy step. Only
        # under EP (the one-forward path, where the exchange bound is agreed).
        from tnd.models.deepseek_v41_graphs import (V41ChunkGraphs, chunk_dec_buckets,
                                                    chunk_graphs_on, chunk_row_buckets)
        if chunk_graphs_on() and self._ep_bound and os.environ.get("TND_V41_ONE_FORWARD", "0") == "1":
            cg = V41ChunkGraphs(r, chunk_dec_buckets(), chunk_row_buckets(), ctx_buckets())
            cg.capture_all(cg.keys(cols, r.block_size), like)
            r.chunk_graphs = cg

    def graph_hits(self) -> dict:
        """Replays and the eager steps by reason, for a log line at shutdown."""
        r = self._runner
        if r is None:
            return {}
        return {"replays": r.graph_replays, "eager": dict(r._graph_eager),
                "chunk_replays": r.chunk_replays, "chunk_eager": dict(r._chunk_eager)}

    def set_window_planes(self, num_planes: int) -> None:
        if self._runner is not None:
            raise RuntimeError("window planes must be set before the first forward")
        if num_planes < 0:
            raise ValueError(f"window planes: {num_planes} < 0")
        self.window_planes = int(num_planes)
        self.uses_window_planes = self.window_planes > 0

    def kv_cache_spec(self, block_size: int, **_unused):
        """The lanes ``V41PagedRunner`` allocates (`deepseek_v41_budget.v41_cache_spec`).
        With window planes the window lives in the plane pool, not in the blocks."""
        from tnd.models.deepseek_v41_budget import v41_cache_spec
        return v41_cache_spec(self.model.cfg, window_planes=self.window_planes)

    def kv_bytes_per_block(self, block_size: int) -> int:
        """Bytes ``V41PagedRunner`` allocates per block (all arenas): the spec's."""
        return self.kv_cache_spec(block_size).bytes_per_block(block_size)

    def host_tier_spec(self, kv_cache=None):
        """Declarative `tnd.kv_host_tier.HostTierSpec` for DeepSeek-V4.1's arenas.

        Covers every per-block arena of ``V41PagedRunner`` (compressed entries,
        pending group accumulators, index keys, Engram look-back token ids, plus
        the FP8 ``V41WindowStore`` vals/scales in ``"blocks"`` when
        ``window_planes == 0`` or in ``"planes"`` under ``WindowPlanePolicy``
        when ``window_planes > 0``). Requires ``self._runner`` to be bound
        (via ``prepare_kv_cache(kv_cache)`` or the first forward)."""
        if self._runner is None:
            raise RuntimeError(
                "DeepSeek-V4.1 host tier: the model has no arenas yet; bind them "
                "via V41ServeModel.prepare_kv_cache(kv_cache) or the first forward"
            )
        from tnd.kv_host_tier import HostTierSpec, PoolTensor, WindowPlanePolicy
        r = self._runner
        bs = int(r.block_size)
        blocks: list[PoolTensor] = []
        for li in sorted(r.comp):
            blocks.append(PoolTensor(f"comp[{li}]", (lambda li=li: self._runner.comp[li]), axis=0))
        for li in sorted(r.pend):
            blocks.append(
                PoolTensor(f"pend[{li}].kv", (lambda li=li: self._runner.pend[li][0]), axis=0)
            )
            blocks.append(
                PoolTensor(f"pend[{li}].score", (lambda li=li: self._runner.pend[li][1]), axis=0)
            )
        for li in sorted(r.keys):
            blocks.append(PoolTensor(f"keys[{li}]", (lambda li=li: self._runner.keys[li]), axis=0))
        blocks.append(PoolTensor("tokens", (lambda: self._runner.tokens), axis=0, unit=bs))
        spaces: dict[str, list[PoolTensor]] = {"blocks": blocks}
        plane_policy = None
        if r.window_planes:
            spaces["planes"] = [
                PoolTensor("window.vals (plane)", (lambda: self._runner.window.vals),
                           axis=1, unit=bs),
                PoolTensor("window.scales (plane)", (lambda: self._runner.window.scales),
                           axis=1, unit=bs),
            ]
            plane_policy = WindowPlanePolicy(gpu_planes=int(r.window_planes))
        else:
            blocks.append(
                PoolTensor("window.vals", (lambda: self._runner.window.vals), axis=1, unit=bs)
            )
            blocks.append(
                PoolTensor("window.scales", (lambda: self._runner.window.scales), axis=1, unit=bs)
            )
        space = getattr(kv_cache, "space", None)
        mapped = (lambda: space.blocks) if getattr(space, "blocks", None) is not None else None
        return HostTierSpec(
            family="v41",
            spaces=spaces,
            logical_gpu_blocks=int(r.num_blocks),
            mapped_blocks=mapped,
            plane_policy=plane_policy,
        )

    def prefill_reserve_bytes(self, max_num_batched_tokens: int) -> int:
        """The plane pool, held back before the block pool is sized (the runner
        base's model-owned reserve). 0 without planes."""
        if not self.window_planes:
            return 0
        from tnd.models.deepseek_v41_window import V41WindowStore
        cfg = self.model.cfg
        roles = [r for r in self.model.roles]
        slots = self.window_planes * cfg.window_size + 1
        return slots * V41WindowStore.bytes_per_slot(len(roles), cfg.head_dim)

    def attach_ep_dispatcher(self, dispatcher, transport=None) -> None:
        """The runner's EP hook (``_ep_runner.maybe_attach_ep_dispatcher``).

        Attaches ``dispatcher`` to every MoE layer, and gives every row-sharded
        Engram table an exchange over the same EP group: ``NcclTransport`` on the
        dispatcher's communicator unless ``transport`` is given (tests). Each
        exchange's capacity is the dispatcher's token budget times the ids a
        token looks up, so no step can overflow it."""
        from tnd._ep_runner import _moe_modules
        from tnd.models.deepseek_v41_engram import EngramLayout
        from tnd.models.deepseek_v41_engram_ep import EngramExchange
        from tnd.models.row_exchange import NcclTransport
        for m in _moe_modules(self.model):
            m.attach_ep_dispatcher(dispatcher)
        sharded = [blk for blk in self.model.layers
                   if getattr(blk, "engram", None) is not None
                   and blk.engram.embed.part < blk.engram.embed.num_embeddings]
        if sharded:
            layout = EngramLayout.from_config(self.model.cfg)
            cap = int(dispatcher.max_tokens()) * layout.n_hash_cols
            tr = transport if transport is not None else NcclTransport(dispatcher)
            self.model.engram_lookup = {
                blk.role.layer: EngramExchange(tr, blk.engram.embed, capacity=cap)
                for blk in sharded}
        self._ep_dispatcher = dispatcher
        # The exchange's row bound on prefill-bearing convoy steps (V41PagedRunner).
        self._ep_bound = int(dispatcher.max_tokens())
        if self._runner is not None:
            self._runner._ep_bound = self._ep_bound

    def set_ep_lockstep(self, plan) -> None:
        self._ep_plan = plan
        if self._runner is not None:
            self._runner.set_ep_lockstep(plan)

    def ep_exchange_plan(self, plan, batch: dict):
        """The step's exchanges for the exchange ledger (`tnd._ep_ledger`), from
        the paged runner (`V41PagedRunner.ep_exchange_plan`). None before the
        runner is bound to a KV pool: nothing can be counted then."""
        if self._runner is None:
            from tnd._ep_ledger import LEDGER
            LEDGER.refuse("the V4.1 paged runner is not bound to a KV pool yet")
            return None
        return self._runner.ep_exchange_plan(plan, batch)

    def prepare_kv_cache(self, kv_cache) -> None:
        """Bind ``V41PagedRunner`` arenas to ``kv_cache`` eagerly when it is an
        ``ArenaOwnedKVCache``.

        Called by `BaseModelRunner.__init__`, `GenerationModelRunner._measure_memory`,
        `GenerationModelRunner.rebuild_kv_after_sleep`, and host-tier attachment so
        `host_tier_spec` works before the first forward even when CUDA graphs are
        disabled (``window_planes > 0``, ``--no-cuda-graph``, explicit
        ``--num-gpu-blocks``, or ``tnd.LLM``). Idempotent when already bound to the
        same pool."""
        from tnd.kv_cache import ArenaOwnedKVCache
        if isinstance(kv_cache, ArenaOwnedKVCache):
            self._runner_for(kv_cache)

    def unbind_kv_cache(self) -> None:
        """Drop the paged runner bound to the current KV pool (its decode graphs
        with it), so the next forward sizes its arenas from the next pool. The
        model runner measures its memory on a probe pool first
        (`GenerationModelRunner._measure_memory`), then captures again."""
        self._runner = None

    def _runner_for(self, kv_cache):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        n, bs = int(kv_cache.num_blocks), int(kv_cache.block_size)
        if self._runner is None:
            self._runner = V41PagedRunner(self.model, n, bs, window_planes=self.window_planes)
            self._runner._ep_bound = self._ep_bound
            if self._ep_plan is not None:
                self._runner.set_ep_lockstep(self._ep_plan)
        elif (self._runner.num_blocks, self._runner.block_size) != (n, bs):
            raise RuntimeError(
                f"the KV pool changed from {self._runner.num_blocks}x{self._runner.block_size} "
                f"to {n}x{bs} blocks after the first forward; the V4.1 arenas are sized once")
        return self._runner

    def forward(self, token_ids, positions, kv_cache=None, slot_mapping=None,
                block_table=None, seq_lens=None, query_start_loc=None, num_decodes=0,
                num_prefills=0, max_seq_len=0, spec_verify_mask=None, num_verify=0,
                spec_slots=None, window_plane_table=None, sample_indices=None):
        """``sample_indices`` (`takes_sample_indices`): one flat row per request, the
        row the model runner samples; the result is then ``[num_reqs, vocab]``
        (`V41PagedRunner.forward`)."""
        if spec_verify_mask is not None or num_verify:
            raise NotImplementedError(
                "speculative verify rows on DeepSeek-V4.1 (DSpark drafting) are "
                "not built yet; serve V4.1 "
                "without --mtp-speculative and without n-gram speculation")
        if kv_cache is None:
            raise ValueError("V41ServeModel needs the server's KV cache (its block pool)")
        runner = self._runner_for(kv_cache)
        return runner.forward(token_ids, positions, kv_cache=kv_cache,
                              slot_mapping=slot_mapping, block_table=block_table,
                              seq_lens=seq_lens, query_start_loc=query_start_loc,
                              num_decodes=num_decodes, num_prefills=num_prefills,
                              max_seq_len=max_seq_len, window_plane_table=window_plane_table,
                              sample_indices=sample_indices)


def _ep_world() -> tuple[int, int]:
    try:
        return int(os.environ.get("TND_EP_WORLD_SIZE", "1")), int(os.environ.get("TND_EP_RANK", "0"))
    except ValueError:
        return 1, 0


# Usable fraction of a GPU's memory for the start-up budget check: 268 of a
# B300's 288 GB (placement plan §1). The runner's own sizing comes later and is
# authoritative; this check only refuses a layout that cannot fit at all.
_USABLE_FRACTION = 268 / 288


def dense_fp8_enabled(device: str) -> bool:
    """``TND_V41_DENSE_FP8``: ``1`` keeps the dense projections' FP8 bytes
    (``V41Model(dense_fp8=True)``), ``0`` dequantises them to bf16 at load. Unset:
    on wherever the MXFP8 tensor-core route runs (a CUDA GPU of the sm_100 family,
    ``deepseek_v4_fp8_linear.mx_gemm_supported``), off elsewhere."""
    raw = os.environ.get("TND_V41_DENSE_FP8", "").strip()
    if raw in ("0", "1"):
        return raw == "1"
    if raw:
        raise ValueError(f"TND_V41_DENSE_FP8={raw!r}; expected '0' or '1'")
    if not str(device).startswith("cuda"):
        return False
    from tnd.models.deepseek_v4_fp8_linear import mx_gemm_supported
    return mx_gemm_supported()


class V41HardwareRefusal(RuntimeError):
    """This GPU generation has no verified DeepSeek-V4.1 start-up path."""


def hardware_family(capability: tuple[int, int] | None, world: int) -> str:
    """``"cpu"``, ``"sm_90"`` or ``"sm_100"``: the GPU generation V4.1 starts on, from the
    compute capability (``None`` = no CUDA device) and the EP world size. Raises
    ``V41HardwareRefusal`` for a generation or layout with no verified path.

    The sm_100 family (B200 10.0, B300 10.3) is where every V4.1 kernel was built and
    measured. Hopper serves only at EP world 1: under EP the experts take the stacked
    MXFP4 route, and on 8x H200 (2026-10-26) its ``F.scaled_grouped_mm`` stopped the
    first forward ("cutlass cannot run Error Internal"). The kernel wrappers decide
    per call and cannot refuse before the weights load, so this check does, and no
    env var lifts it.

    This check is the floor, not the layout choice. The auto config
    (``csrc/serve_auto/profiles/deepseek-v41-flash.json``) refuses H100 / H200 at every
    GPU count, so the Hopper EP-world-1 road is reached only by a hand launch
    (``tnd-serve --layout ...`` or ``python -m tnd.serve``, both with ``TND_V41_SERVE=1``) and is
    unmeasured. Every GPU this check refuses, the auto config refuses too."""
    if capability is None:
        return "cpu"
    major, minor = capability
    sm = f"sm_{major}{minor}"
    if major == 10:
        return "sm_100"
    if major == 9:
        if world == 1:
            return "sm_90"
        raise V41HardwareRefusal(
            f"V4.1 expert parallelism on Hopper has no verified expert kernel. This GPU is "
            f"{sm} at EP world {world}; the last such run (8x H200, 2026-10-26) stopped at "
            f"the first forward in the experts' F.scaled_grouped_mm. TND_V4_MOE_KERNEL does "
            f"not lift this check. Hopper serves V4.1 only at EP world 1.")
    raise V41HardwareRefusal(
        f"V4.1 is unverified on {sm} (compute capability {major}.{minor}). It starts on the "
        f"sm_100 family (compute capability 10.x) at any EP world, and on Hopper (9.x) at EP "
        f"world 1.")


def check_hardware(device) -> tuple[str, tuple[int, int] | None]:
    """``(hardware_family(...), capability)`` for ``device`` at this process's EP world."""
    dev = torch.device(device)
    capability = (tuple(torch.cuda.get_device_capability(dev))
                  if dev.type == "cuda" and torch.cuda.is_available() else None)
    world, _ = _ep_world()
    return hardware_family(capability, world), capability


def log_roads(family: str, capability: tuple[int, int] | None, world: int, dense_fp8: bool,
              device) -> None:
    """One line a benchmark checks on every rank: which roads this process may use. It
    states what is eligible here; each wrapper still decides per call."""
    from tnd.models.deepseek_v41_paged import _decode_road, _fi_decode_allowed, _mhc_fused_mode
    gpu = family if capability is None else f"{family} ({capability[0]}.{capability[1]})"
    if family == "sm_90":
        # `_attend_cuda` (deepseek_v41_model.py) returns None without Triton or with a
        # head dim that is not a power of two, and the torch reference runs.
        attention = ("FlashMLA and FlashInfer sparse attention not eligible (need sm_100); "
                     "eligible: sparse_attn_2src where Triton and the head shape allow, else "
                     "the torch reference")
    elif family == "sm_100":
        attention = "FlashInfer sparse decode " + (
            "allowed" if _fi_decode_allowed() else "off (TND_V41_FI_DECODE=0)")
    else:
        attention = "FlashInfer sparse decode not available on this device"
    if world > 1:
        from tnd.models.deepseek_v4_stacked_experts import moe_kernel_name
        experts = f"stacked ({moe_kernel_name()})"
    else:
        experts = "per-expert"
    logger.info("DeepSeek-V4.1 kernels: configured roads on %s at EP world %d: dense "
                "projections %s; decode road %s; %s; experts %s; mHC step %s", gpu, world,
                "FP8 32x32 (Fp8BlockLinear)" if dense_fp8 else "bf16 (dequantised at load)",
                _decode_road(), attention, experts, _mhc_fused_mode(device))


def check_rank_fits(cfg: V41Config, world: int, rank: int, device: str,
                    engram_offload: bool = False, dense_fp8: bool = False) -> None:
    """Refuse, before any weight is read, an EP layout whose weights + EP buffers +
    reserve leave no KV on this GPU (``deepseek_v41_budget.rank_budget``). CUDA
    devices only; on CPU there is nothing to measure."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return
    from tnd.models.deepseek_v41_budget import rank_budget
    total = torch.cuda.get_device_properties(torch.device(device)).total_memory
    rank_budget(cfg, world, int(total * _USABLE_FRACTION), rank=rank,
                engram_offload=engram_offload, dense_fp8=dense_fp8)


def load_v41_for_serving(model_name_or_path: str, raw: Mapping[str, Any], dtype: str = "auto",
                         device: str = "cuda", quantization: str | None = None,
                         hasher: NgramHasher | None = None):
    """``(V41ServeModel, hf_config)`` for ``tnd.model_loader.load_model``.

    ``hasher`` overrides the tokenizer-built Engram hasher (tests use a tiny one).
    """
    from tnd.models.deepseek_v41_model import V41Model
    from tnd.models.deepseek_v41_weights import load_v41_checkpoint
    from tnd.models.deepseek_v4_weights import resolve_snapshot_dir

    if not serve_enabled():
        raise RuntimeError("load_v41_for_serving needs TND_V41_SERVE=1")
    if quantization:
        raise ValueError(f"DeepSeek-V4.1 is served from its own FP8/FP4 checkpoint; "
                         f"--quantization {quantization!r} does not apply")
    if dtype not in (None, "auto", "bfloat16", "bf16", torch.bfloat16):
        raise ValueError(f"DeepSeek-V4.1 runs in bfloat16 (its reference dtype), not {dtype!r}")
    world, rank = _ep_world()
    try:
        family, capability = check_hardware(device)
    except V41HardwareRefusal as exc:
        logger.error("%s", exc)
        raise
    cfg = V41Config.from_dict(raw)
    # TND_V41_ENGRAM_OFFLOAD=1: Engram tables in host memory (EngramTable(offload=True)).
    engram_offload = os.environ.get("TND_V41_ENGRAM_OFFLOAD", "0") == "1"
    dense_fp8 = dense_fp8_enabled(device)
    log_roads(family, capability, world, dense_fp8, device)
    if world > 1:
        check_rank_fits(cfg, world, rank, device, engram_offload=engram_offload,
                        dense_fp8=dense_fp8)
    hf = hf_config_for(raw, model_name_or_path)
    snapshot = resolve_snapshot_dir(model_name_or_path)
    if hasher is None:
        hasher = build_hasher(cfg, snapshot, device=device)
    with torch.device("meta"):
        # Under EP each rank builds only its share: stacked experts for its slice
        # (V4StackedExperts reads TND_EP_WORLD_SIZE / TND_EP_RANK) and one row
        # shard of each Engram table; the loader reads only those bytes.
        inner = V41Model(cfg, hasher, max_batch_size=1,
                         max_seq_len=hf.max_position_embeddings, eager_caches=False,
                         stacked_experts=world > 1, engram_shard=(rank, world),
                         engram_offload=engram_offload, dense_fp8=dense_fp8)
    inner.to_empty(device=device)
    inner.rebuild_derived_buffers(device)
    report = load_v41_checkpoint(inner, snapshot)
    # The loader's dequantise and stacking temporaries stay in PyTorch's caching
    # allocator, and the KV sizer counts cached memory as used. On 4x B200
    # (2026-10-14) that left 0 blocks (KVPoolStarved); releasing it gave 7,318.
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        # Before the KV pool is sized, so the pool leaves room for FlashInfer's workspace.
        from tnd.models.deepseek_v41_paged import calibrate_decode_attention, calibrate_mhc
        calibrate_decode_attention(cfg.n_heads, cfg.head_dim, cfg.window_size, device)
        # Where the tiled mHC pair beats the row kernels at D = 5,120 on this GPU
        # (V4.1 fused kernels, row 1), before any graph records it.
        calibrate_mhc(inner)
    model = V41ServeModel(inner)
    # Window planes: serve.py publishes the plane count (TND_V41_WINDOW_PLANES=1).
    planes = int(os.environ.get("TND_WINDOW_PLANES", "0") or 0)
    if planes:
        model.set_window_planes(planes)
    model.eval()
    model.load_report = report
    return model, hf
