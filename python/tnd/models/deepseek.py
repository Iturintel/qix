"""DeepSeek-V2 / V3 model with Multi-head Latent Attention (MLA).

Implements ``TndDeepseekV2ForCausalLM`` — same forward contract as
``TndLlamaForCausalLM`` — for the DeepSeek-V2 / V2-Lite / V3 / R1 architecture
family, plus **GLM-5.2** (``glm_moe_dsa``, DeepSeek-V3.2-family: same MLA and
checkpoint naming, sigmoid + ``noaux_tc`` router; its DSA sparse-attention
indexer is gated by ``TND_ENABLE_DSA=1`` and used in the prefill path, while
its MTP layer remains deliberately unbuilt). The novel piece is **MLA**: instead
of caching per-head K/V, a single
low-rank *latent* vector (``kv_lora_rank + qk_rope_head_dim`` wide) is cached
per token, and the decode path absorbs ``W_UK`` / ``W_UV`` into the query/output
so attention runs in latent space (MQA-shaped, one KV "head").

Two attention regimes (the MLA attention backend design, binding):

- **Decode** (1 token/seq, rows ``[:num_decodes]``): absorbed-MQA. The query
  nope half is multiplied by ``W_UK`` to live in latent space, FlashInfer's
  ``BatchMLAPagedAttentionWrapper`` (via ``kv_cache._mla_runner.run_only``)
  attends the paged latent cache, and the latent-space output is multiplied by
  ``W_UV`` back to value space, then ``o_proj``.
- **Prefill** (variable tokens/seq, rows ``[num_decodes:]``): materialize full
  per-head ``k_nope`` (``W_UK``) and ``v`` (``W_UV``), concat the RoPE pe slice
  (broadcast across heads), and either run per-sequence SDPA (default) or,
  when DSA is enabled, select the top-``index_topk`` KV positions with
  ``build_dsa_index`` and run sparse attention over the gathered slots.

The latent (576-wide) is written to the paged cache for **all** rows (decode +
prefill) via ``write_mla_kv_cache`` so later decode steps read it.

MoE layers use a real **sparse MoE** (router → top-k routed experts + shared
experts; softmax/greedy routing for V2-Lite, sigmoid/``noaux_tc`` for V3 and
GLM-5.2 — see ``DeepseekMoE``). On CUDA the experts run through a
**graph-capturable Triton fused grouped-GEMM** (``tnd.kernels.fused_moe_triton``,
the vLLM/SGLang A100 path); a naive per-expert loop is the eager/CPU fallback.
``first_k_dense_replace`` is honored (the first K layers are genuinely dense).
RMSNorm / residual threading / ``lm_head`` mirror ``models/llama.py``.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from tnd._ep_ledger import LEDGER as _LEDGER
from tnd.attention import write_mla_kv_cache
from tnd.config import ep_expert_shard, moe_ep_hybrid, mla_chunk_prefill
from tnd.kernels.rmsnorm import add_rmsnorm, rmsnorm
from tnd.rotary_embedding import RotaryEmbedding, get_rope
from tnd.rotary_embedding import resolve_rope_theta as _resolve_rope_theta  # noqa: F401  (tests import it here)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tnd.kv_cache import MLAPagedKVCache


_TRITON_AVAILABLE: bool | None = None


def _try_triton():
    global _TRITON_AVAILABLE
    if _TRITON_AVAILABLE is not None:
        return _TRITON_AVAILABLE
    try:
        from tnd.kernels.triton_kernels import silu_and_mul  # noqa: F401
        _TRITON_AVAILABLE = True
    except Exception:
        _TRITON_AVAILABLE = False
    return _TRITON_AVAILABLE


class RMSNorm(nn.Module):
    """Identical semantics to ``models/llama.RMSNorm`` (re-declared here to keep
    the MLA model self-contained; same CUDA op, ``tnd/kernels/rmsnorm.py``)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is not None:
            return add_rmsnorm(x, residual, self.weight, self.eps)
        return rmsnorm(x, self.weight, self.eps)


def yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    """DeepSeek YaRN magnitude scaling for the *attention logits*.

    Design §7.1 BINDING: ``yarn_get_mscale(s, d) = 0.1 * d * log(s) + 1`` for
    ``s > 1`` (else 1.0). ``s`` is ``rope_scaling["factor"]``, ``d`` is
    ``rope_scaling["mscale_all_dim"]``. This is the DeepSeek-specific
    ``mscale_all_dim`` term (distinct from the RoPE attention-temperature mscale
    in ``rotary_embedding.py``); ``sm_scale`` is multiplied by ``mscale²``.
    """
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _tp_group_world(tp_group) -> int:
    """Extract world size from a ``TpGroup`` or a ``TpShard`` geometry object."""
    if hasattr(tp_group, "world_size") and callable(tp_group.world_size):
        return tp_group.world_size()
    return getattr(tp_group, "world", 1)


def _tp_group_rank(tp_group) -> int:
    """Extract rank from a ``TpGroup`` or a ``TpShard`` geometry object."""
    if hasattr(tp_group, "rank") and callable(tp_group.rank):
        return tp_group.rank()
    return getattr(tp_group, "rank", 0)


def _shard_linear_out(linear: nn.Linear | None, local_out: int, rank: int) -> None:
    """Slice a ``nn.Linear`` along its output dimension to this TP rank's shard.

    Idempotent: if the weight is already the local size, only the module's
    ``out_features`` attribute is refreshed.
    """
    if linear is None or not isinstance(linear, nn.Linear):
        return
    full_out = linear.weight.shape[0]
    if full_out == local_out:
        linear.out_features = local_out
        return
    if full_out % local_out != 0:
        raise RuntimeError(
            f"TP output shard: cannot split {full_out} outputs into "
            f"local size {local_out}"
        )
    start = rank * local_out
    end = start + local_out
    new_weight = linear.weight.data[start:end]
    linear.out_features = local_out
    linear.weight = nn.Parameter(new_weight, requires_grad=False)
    if linear.bias is not None:
        linear.bias = nn.Parameter(linear.bias.data[start:end], requires_grad=False)


def _shard_embedding_rows(
    emb: nn.Embedding | None, local_vocab: int, rank: int,
) -> None:
    """Slice an ``nn.Embedding`` along the vocab dimension to this rank's shard.

    The vocab-parallel counterpart of ``_shard_linear_out``: rank ``r`` keeps
    padded-vocab rows ``[r * local_vocab, (r + 1) * local_vocab)``, matching the
    contiguous rank-ordered layout that ``model_loader.shard_tensor`` produces
    for ``_TP_VOCAB_SUFFIXES``.

    Idempotent: if the table is already the local size, only
    ``num_embeddings`` is refreshed. ``shard_for_tp`` is called twice (once by
    the loader with a geometry object, once by the runner attaching the real
    group), so a second call must not re-slice an already-sharded table.
    """
    if emb is None or not isinstance(emb, nn.Embedding):
        return
    full_vocab = emb.weight.shape[0]
    if full_vocab == local_vocab:
        emb.num_embeddings = local_vocab
        return
    if full_vocab % local_vocab != 0:
        raise RuntimeError(
            f"TP vocab shard: cannot split {full_vocab} embedding rows into "
            f"local size {local_vocab}"
        )
    start = rank * local_vocab
    end = start + local_vocab
    new_weight = emb.weight.data[start:end]
    emb.num_embeddings = local_vocab
    emb.weight = nn.Parameter(new_weight, requires_grad=False)


def _vocab_parallel_embed(
    emb: nn.Embedding, token_ids: torch.Tensor, lo: int, local: int,
) -> torch.Tensor:
    """Look up GLOBAL ``token_ids`` in this rank's vocab shard.

    ``emb`` holds padded-vocab rows ``[lo, lo + local)``. Ids outside that range
    belong to another rank: they are clamped to a valid local index so the
    gather stays in bounds, then their output rows are zeroed. Summing the
    per-rank results (the caller's all-reduce) therefore reproduces the
    single-GPU lookup exactly -- every token is contributed by exactly one rank
    and by zeros everywhere else.

    Two fused elementwise device ops over ``[num_tokens]``; no host sync, so the
    decode path stays CUDA-graph capturable.
    """
    mask = (token_ids >= lo) & (token_ids < lo + local)
    hidden = emb((token_ids - lo).clamp_(0, local - 1))
    hidden.mul_(mask.unsqueeze(-1))
    return hidden


def _shard_linear_in(linear: nn.Linear | None, local_in: int, rank: int) -> None:
    """Slice a ``nn.Linear`` along its input dimension to this TP rank's shard.

    Idempotent: if the weight is already the local size, only the module's
    ``in_features`` attribute is refreshed.
    """
    if linear is None or not isinstance(linear, nn.Linear):
        return
    full_in = linear.weight.shape[1]
    if full_in == local_in:
        linear.in_features = local_in
        return
    if full_in % local_in != 0:
        raise RuntimeError(
            f"TP input shard: cannot split {full_in} inputs into "
            f"local size {local_in}"
        )
    start = rank * local_in
    end = start + local_in
    new_weight = linear.weight.data[:, start:end]
    linear.in_features = local_in
    linear.weight = nn.Parameter(new_weight, requires_grad=False)


def _dsa_scores_and_index(
    q: torch.Tensor,
    k: torch.Tensor,
    top_k: int,
    causal: bool = False,
    q_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention scores and their top-``top_k`` KV positions, from one matmul.

    Args:
        q: Query tensor with shape ``[..., S, D]`` (the last two dims are the
            query length ``S`` and the head dimension ``D``).
        k: Key tensor with shape ``[..., K, D]`` (the last two dims are the
            KV length ``K`` and the head dimension ``D``).
        top_k: Number of KV positions to select per query.
        causal: If True, mask positions to the right of the current query
            position to ``-inf`` before selecting top-k (typical prefill use).
        q_offset: Absolute position of ``q[..., 0, :]`` in the sequence. Query
            row ``j`` is then position ``q_offset + j``, which is what makes the
            causal mask correct when the caller scores one TILE of queries at a
            time instead of the whole sequence.

    Returns:
        ``(scores, index)`` with shapes ``[..., S, K]`` and
        ``[..., S, min(top_k, K)]``. The scores come back with the caller
        because the DSA prefill path needs both, and recomputing ``q @ k^T``
        to get the second one would double the cost of the most expensive
        step here.
    """
    scores = torch.matmul(q, k.transpose(-2, -1))  # [..., S, K]
    if causal:
        S = scores.size(-2)
        K = scores.size(-1)
        q_pos = (
            torch.arange(S, device=scores.device).unsqueeze(-1) + q_offset
        )                                                        # [S, 1]
        k_pos = torch.arange(K, device=scores.device).unsqueeze(0)   # [1, K]
        mask = k_pos > q_pos                                         # [S, K]
        # Broadcast mask to the full scores shape.
        for _ in range(scores.dim() - 2):
            mask = mask.unsqueeze(0)
        scores = scores.masked_fill(mask.expand_as(scores), float("-inf"))
    kk = min(top_k, scores.size(-1))
    return scores, scores.topk(kk, dim=-1).indices   # [..., S, kk]


def build_dsa_index(
    q: torch.Tensor,
    k: torch.Tensor,
    top_k: int,
    causal: bool = False,
    q_offset: int = 0,
) -> torch.Tensor:
    """Compute the top-``top_k`` KV positions for DSA sparse attention.

    Thin wrapper over :func:`_dsa_scores_and_index` for callers that want the
    index and not the scores. Same argument meanings; see that function.

    Returns:
        Sparse index of selected KV positions, shape ``[..., S, top_k]``.
        If ``K < top_k`` the returned index is padded to length ``K``.
    """
    return _dsa_scores_and_index(q, k, top_k, causal, q_offset)[1]


# Bytes of working set one score element costs inside _prefill_sdpa_sparse: the
# scores themselves, the scaled+masked copy, the boolean keep-mask and the fp32
# softmax all have [H, tile, K] shape. Rounded up from ~13 so the budget is a
# ceiling rather than a hope.
_DSA_SCORE_BYTES_PER_ELEM = 16


def _dsa_query_tile(num_heads: int, kv_len: int) -> int:
    """How many queries ``_prefill_sdpa_sparse`` may score at once.

    Peak memory for one tile is
    ``num_heads * tile * kv_len * _DSA_SCORE_BYTES_PER_ELEM``, so the tile is
    whatever fits ``TND_DSA_SCORE_BUDGET_MB`` (default 512). This is the same
    idea as ``TND_MLA_CHUNK_PREFILL_SIZE`` in :meth:`_prefill_sdpa_chunked`,
    except it bounds the QUERY axis: DSA has to see every KV position to rank
    it, so the KV axis is not the one that can be chunked away.
    """
    budget_mb = int(os.environ.get("TND_DSA_SCORE_BUDGET_MB", "512"))
    if budget_mb <= 0:
        raise ValueError(
            f"TND_DSA_SCORE_BUDGET_MB must be > 0, got {budget_mb}"
        )
    per_query = max(1, num_heads * kv_len * _DSA_SCORE_BYTES_PER_ELEM)
    return max(1, min(kv_len, (budget_mb << 20) // per_query))


class DeepseekV2MLP(nn.Module):
    """Dense gate+up MLP (fused), matching ``LlamaMLP``.

    Used for the genuinely-dense layers (``< first_k_dense_replace``) and as the
    dense **stub** standing in for MoE layers in the MLA correctness proof.
    ``intermediate_size`` may be overridden (MoE shared/expert dims differ from
    the dense ``intermediate_size``).
    """

    # TP Phase 0 glue points. Class-level ``None`` keeps the single-GPU path
    # unchanged when no group is attached.
    _tp_group = None
    _tp_all_reduce = None

    def __init__(self, config: PretrainedConfig, intermediate_size: int | None = None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            intermediate_size if intermediate_size is not None
            else config.intermediate_size
        )
        self.gate_up_proj = nn.Linear(
            self.hidden_size, 2 * self.intermediate_size, bias=False,
        )
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        # DeepSeek-V4 `swiglu_limit` (10.0 on both released variants). 0/absent
        # keeps the unclamped path, so every pre-V4 config is byte-identical.
        self.swiglu_limit = float(getattr(config, "swiglu_limit", 0.0) or 0.0)
        self.act_fn = nn.SiLU()
        # Dense MLPs reduce their own partial output; shared experts inside a
        # DeepseekMoE are summed into the routed output and reduced once there.
        self._tp_reduce_output = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)
        # CLAMPED SwiGLU (DeepSeek-V4 `swiglu_limit`). Reference:
        # DeepSeek-V4-Flash inference/model.py Expert.forward --
        #     up   = clamp(up,  min=-limit, max=+limit)
        #     gate = clamp(gate,           max=+limit)
        # THE CLAMP IS ASYMMETRIC. `up` is bounded both ways; `gate` only from
        # ABOVE, because SiLU is already bounded below (min ~= -0.278) and
        # clamping it from below would move outputs the reference never moves.
        # Writing it symmetrically is the obvious mistake and produces plausible
        # wrong numbers on large activations rather than an error.
        #
        # The clamp runs in fp32, as the reference does: it takes `.float()` on
        # both halves before clamping, so clamping in bf16 would round the bound
        # itself.
        #
        # The fused Triton path has no clamp, so a limited config takes the
        # split path. That is slower and correct; the kernel gains a clamp in
        # Phase 3, where it is a perf item rather than a correctness one.
        if self.swiglu_limit and self.swiglu_limit > 0:
            gate, up = gate_up.split(self.intermediate_size, dim=-1)
            lim = float(self.swiglu_limit)
            gate = gate.float().clamp(max=lim)
            up = up.float().clamp(min=-lim, max=lim)
            inter = (F.silu(gate) * up).to(gate_up.dtype)
        elif x.is_cuda and _try_triton():
            from tnd.kernels.triton_kernels import silu_and_mul_split
            inter = silu_and_mul_split(gate_up, self.intermediate_size)
        else:
            gate, up = gate_up.split(self.intermediate_size, dim=-1)
            inter = self.act_fn(gate) * up
        out = self.down_proj(inter)
        if self._tp_reduce_output and self._tp_all_reduce is not None:
            out = self._tp_all_reduce(self._tp_group, out)
        return out


class GroupedLowRankOutProj(nn.Module):
    """DeepSeek-V4's output projection: grouped, then low-rank, then dense.

    TND's MLA layer has a single dense ``o_proj`` of shape
    ``[hidden, n_heads*v_head_dim]``. V4 replaces it with two stages, and the
    first is applied PER GROUP:

        o    = o.view(..., n_groups, n_heads*head_dim // n_groups)
        wo_a = wo_a.weight.view(n_groups, o_lora_rank, -1)
        o    = einsum("bsgd,grd->bsgr", o, wo_a)      # per-group down-project
        x    = wo_b(o.flatten(2))                     # then dense to hidden

    Reference: DeepSeek-V4-Flash ``inference/model.py`` lines 537-542, with
    ``wo_a = ColumnParallelLinear(n_heads*head_dim // n_groups,
    n_groups*o_lora_rank)`` and ``wo_b = RowParallelLinear(n_groups*o_lora_rank,
    dim)``.

    THE GROUPING IS NOT A RESHAPE OF ONE MATMUL. Each group has its OWN
    ``[o_lora_rank, head_dim*n_heads/n_groups]`` slice of ``wo_a``, so a single
    dense GEMM over the concatenation would mix groups and is a different
    function. V4-Pro has ``o_groups=16``, V4-Flash ``o_groups=8``; both carry
    ``o_lora_rank=1024``.

    ``wo_a`` is stored as ONE ``[n_groups*o_lora_rank, in_per_group]`` tensor and
    viewed per group, matching the checkpoint's layout -- not as ``n_groups``
    separate Linears, which would not load.
    """

    def __init__(self, n_heads: int, head_dim: int, n_groups: int,
                 o_lora_rank: int, hidden_size: int) -> None:
        super().__init__()
        if (n_heads * head_dim) % n_groups != 0:
            raise ValueError(
                f"GroupedLowRankOutProj: n_heads*head_dim "
                f"({n_heads}*{head_dim}={n_heads*head_dim}) is not divisible by "
                f"o_groups={n_groups}; the per-group input width would be "
                "fractional."
            )
        self.n_groups = n_groups
        self.o_lora_rank = o_lora_rank
        self.in_per_group = (n_heads * head_dim) // n_groups
        # Column-parallel in the reference: out = n_groups * o_lora_rank.
        self.wo_a = nn.Linear(self.in_per_group, n_groups * o_lora_rank, bias=False)
        # Row-parallel in the reference: in = n_groups * o_lora_rank.
        self.wo_b = nn.Linear(n_groups * o_lora_rank, hidden_size, bias=False)

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        """``o``: ``[..., n_heads*head_dim]`` -> ``[..., hidden_size]``."""
        lead = o.shape[:-1]
        o = o.reshape(*lead, self.n_groups, self.in_per_group)
        wo_a = self.wo_a.weight.view(self.n_groups, self.o_lora_rank, self.in_per_group)
        # "...gd,grd->...gr" -- the reference's "bsgd,grd->bsgr" with the leading
        # dims left free, so this serves both [T, ...] (TND's flat token layout)
        # and [B, S, ...] without a caller-side reshape.
        o = torch.einsum("...gd,grd->...gr", o, wo_a)
        return self.wo_b(o.reshape(*lead, self.n_groups * self.o_lora_rank))


class DeepseekMoE(nn.Module):
    """DeepSeek-V2/V3-family sparse MoE: a router selecting top-k of
    ``n_routed_experts`` plus always-on shared experts.

    Two routing variants, selected by config (``scoring_func`` / ``topk_method``):

    - **V2-Lite** (defaults): ``scoring_func="softmax"``, ``topk_method="greedy"``
      — fp32 softmax over the gate logits, plain top-k. 64 routed experts, 6
      per token, 2 shared, no group routing (``n_group=1``).
    - **V3 / GLM-5.2** (``glm_moe_dsa``): ``scoring_func="sigmoid"``,
      ``topk_method="noaux_tc"`` — DeepSeek-V3 bias-corrected routing. The
      router GEMM and sigmoid run in fp32 (GLM ``moe_router_dtype="float32"``,
      matching HF ``GlmMoeDsaTopkRouter``); expert *selection* uses the
      bias-corrected scores ``sigmoid(logits) + e_score_correction_bias`` while
      the expert *weights* are the ORIGINAL sigmoid scores at the selected
      indices (the bias is a load-balancing correction, not a probability).
      Only ``n_group=1`` is implemented — GLM-5.2 and V3 both ship
      ``n_group=1``, where group-limited routing is a no-op. The correction
      bias lives on the gate module so the checkpoint key
      ``mlp.gate.e_score_correction_bias`` loads 1:1 (HF keeps it fp32-strict;
      TND upcasts it at use time).

    Selected weights are optionally renormalized (``norm_topk_prob``) and scaled
    by ``routed_scaling_factor``. Any other ``topk_method`` (e.g. V2-full's
    ``group_limited_greedy``) or ``n_group > 1`` raises ``NotImplementedError``
    at construction — fail loud, never silently mis-route.

    On CUDA the experts run through a **graph-capturable Triton fused
    grouped-GEMM** (``tnd.kernels.fused_moe_triton.fused_experts``; the
    vLLM/SGLang A100 path — sm_80 has no ``_grouped_mm``/CUTLASS-MoE). Set via
    ``process_weights_after_loading`` (stacks experts into ``w1[E,2I,K]`` /
    ``w2[E,K,I]``). The naive per-expert loop (``_forward_naive``) is the
    eager/CPU fallback + the brute-force-oracle reference; toggle with
    ``self._use_fused`` or the env var ``TND_DISABLE_FUSED_MOE=1``.
    """

    def __init__(self, config: PretrainedConfig,
                 layer_idx: int | None = None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.n_routed = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = getattr(config, "norm_topk_prob", False)
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.scoring_func = getattr(config, "scoring_func", "softmax")
        self.topk_method = getattr(config, "topk_method", "greedy")
        self.n_group = getattr(config, "n_group", 1) or 1
        # HASH ROUTING, per layer. Reference: `self.hash = layer_id <
        # args.n_hash_layers`, so it is the FIRST N MoE layers, decided by index
        # -- not a property of the config alone. `layer_idx` is passed by the
        # decoder layer; absent (pre-V4 callers) it defaults to a value that can
        # never be a hash layer, so every existing model is untouched.
        self.num_hash_layers = int(
            getattr(config, "num_hash_layers", 0)
            or getattr(config, "n_hash_layers", 0) or 0
        )
        self.hash_routing = (
            self.num_hash_layers > 0 and layer_idx is not None
            and int(layer_idx) < self.num_hash_layers
        )
        if self.hash_routing:
            # [vocab_size, top_k] int32 in the checkpoint. Registered as a
            # non-persistent buffer, not a Parameter: it is an index table, it
            # must never take a gradient, and `model.to(dtype)` must not cast it
            # to bf16 -- an int32 table silently becoming floating point is the
            # same class of bug as the e4m3 payload widening in the loader.
            self.register_buffer(
                "tid2eid",
                torch.zeros(int(config.vocab_size), self.top_k, dtype=torch.int32),
                persistent=True,
            )
        if self.scoring_func not in ("softmax", "sigmoid", "sqrtsoftplus"):
            raise NotImplementedError(
                f"DeepseekMoE: scoring_func={self.scoring_func!r} is not "
                f"implemented; supported: softmax (V2-Lite), sigmoid "
                f"(V3 / GLM-5.2), sqrtsoftplus (V4). An unrecognised value "
                f"used to fall through to softmax and route to the wrong "
                f"experts silently."
            )
        if self.topk_method not in ("greedy", "noaux_tc"):
            raise NotImplementedError(
                f"DeepseekMoE: topk_method={self.topk_method!r} is not implemented "
                f"(supported: 'greedy', 'noaux_tc'); refusing to silently mis-route."
            )
        if self.n_group > 1:
            raise NotImplementedError(
                f"DeepseekMoE: group-limited routing (n_group={self.n_group}) is "
                f"not implemented; only n_group=1 (V2-Lite greedy, V3/GLM-5.2 "
                f"noaux_tc) is supported."
            )
        moe_inter = getattr(config, "moe_intermediate_size", config.intermediate_size)
        self.moe_inter = moe_inter

        # EP Phase 0 (the expert-parallel dispatcher): the
        # expert shard is deduced from TND_EP_WORLD_SIZE/TND_EP_RANK (aborts
        # loudly on E % N != 0). world=1 (default) builds the full expert set —
        # byte-identical to pre-EP. The router stays GLOBAL (n_routed logits);
        # only the expert ModuleList is sharded. This rank holds global experts
        # [ep_expert_offset, ep_expert_offset + n_routed_local).
        self.ep_world, self.ep_rank, self.n_routed_local = ep_expert_shard(
            self.n_routed,
        )
        self.ep_expert_offset = self.ep_rank * self.n_routed_local

        # Router (gate). HF key: mlp.gate.weight ; produces per-expert logits.
        self.gate = nn.Linear(self.hidden_size, self.n_routed, bias=False)
        if self.scoring_func == "sigmoid":
            # V3 / GLM-5.2 noaux_tc correction bias. HF (modeling_glm_moe_dsa,
            # modeling_deepseek_v3) and vLLM (deepseek_v2.py) both keep it on
            # the gate module, so `mlp.gate.e_score_correction_bias` loads 1:1.
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.zeros(self.n_routed)
            )
        elif self.scoring_func == "sqrtsoftplus" and not self.hash_routing:
            # DeepSeek-V4 noaux_tc correction bias. The reference Gate class
            # (model.py:562) sets ``self.bias = nn.Parameter(...)`` on
            # non-hash layers; TND stores it as ``e_score_correction_bias``
            # on the gate module so ``_route`` reads it via
            # ``getattr(self.gate, "e_score_correction_bias", None)``.
            # Hash layers carry no bias (the reference sets ``self.bias =
            # None``), so only non-hash layers get this parameter.
            self.gate.e_score_correction_bias = nn.Parameter(
                torch.zeros(self.n_routed)
            )
        self.experts = nn.ModuleList([
            DeepseekV2MLP(config, intermediate_size=moe_inter)
            for _ in range(self.n_routed_local)
        ])
        n_shared = getattr(config, "n_shared_experts", 0) or 0
        self.shared_experts = (
            DeepseekV2MLP(config, intermediate_size=moe_inter * n_shared)
            if n_shared > 0 else None
        )
        if self.shared_experts is not None:
            # Shared experts are summed into the routed expert output; the MoE
            # layer performs a single all-reduce over the combined result.
            self.shared_experts._tp_reduce_output = False

        # Fused-MoE path: a graph-capturable grouped-GEMM Triton kernel replaces
        # the per-expert Python loop once weights are stacked. Enabled by
        # default; ``_stacked`` is set by ``process_weights_after_loading``.
        # WIRED, not "may be wired later" (the docstring above promised this
        # flag and nothing read it -- `TND_DISABLE_FUSED_MOE` appeared exactly
        # once in the tree, in prose). Escape hatch AND bisection tool: an
        # illegal memory access inside `invoke_fused_moe_kernel` on GLM-5.2 at
        # ~50k input (2026-09-01, 8xB300) could not be isolated to the fused
        # kernel because there was no way to take it out of the path. The naive
        # loop is slower and is the brute-force oracle, so it also answers
        # "is the fused result even right?".
        self._use_fused = os.environ.get("TND_DISABLE_FUSED_MOE", "0") not in ("1", "true", "True")
        # The router tail (score -> top-k -> renormalise -> scale -> cast) as one Triton
        # launch on CUDA (`tnd.kernels.moe_router_triton`), in place of ~8-10 eager kernels per
        # layer. Hash-routed layers and rows wider than `MAX_EXPERTS` keep the eager tail.
        # `TND_DISABLE_FUSED_ROUTER=1` is the A/B override, not a tuning knob.
        from tnd.kernels.moe_router_triton import router_topk_supported
        self._fused_router = (
            not self.hash_routing
            and router_topk_supported(self.n_routed, self.top_k, self.scoring_func)
            and os.environ.get("TND_DISABLE_FUSED_ROUTER", "0") not in ("1", "true", "True")
        )
        self._stacked = False
        # EP Phase 0: the process-wide EpDispatcher holder, attached post-load
        # via ``attach_ep_dispatcher`` (the ``kv_cache._mla_runner`` idiom).
        # None == pre-EP path, byte-identical.
        self._ep_dispatcher = None
        self._ep_hybrid = False  # TP+EP hybrid; set by attach_ep_dispatcher
        self._fp8_resident = False  # loader flips on with the fp8 SoA stacks
        # loader flips on with the packed int4 stacks (w1_packed/w2_packed
        # + group scales). Kimi-K2.7's experts are 1.89 TiB as bf16 and
        # 472 GiB packed, so this path never materializes a dense expert.
        self._int4_resident = False
        self._int4_group_size = 0

        # TP Phase 0 glue point.
        self._tp_group = None
        self._tp_all_reduce = None

    def _ensure_stacked(self) -> None:
        """Lazily stack expert weights on first use, freeing the per-expert
        Linears (production path — the naive loop is no longer reachable, so
        peak memory stays ≈1× the experts instead of 2× = OOM on a 40GB card)."""
        if not self._stacked:
            self.process_weights_after_loading(free_experts=True)

    def process_weights_after_loading(self, free_experts: bool = False) -> None:
        """Stack the per-expert weights into the kernel's ``[E, N, K]`` layout.

        TND ``nn.Linear.weight`` is already ``[out, in]`` (== the kernel's B
        tensor ``[N, K]``), so NO transpose is needed:
          - ``w1[e] = experts[e].gate_up_proj.weight`` -> ``[2I, K]``  (gate|up)
          - ``w2[e] = experts[e].down_proj.weight``    -> ``[K, I]``

        With EP active (``TND_EP_WORLD_SIZE`` > 1) only the LOCAL shard was
        loaded, so the stacks are ``w1[E_loc,2I,K]`` / ``w2[E_loc,K,I]`` —
        contiguous in local expert order, exactly what ``fused_experts_slots``
        indexes with the dispatcher's ``recv_local_ids``.

        Registered as non-persistent buffers. ``free_experts=True`` drops the
        source ``self.experts`` afterward (the fused path is then the only
        consumer; the naive loop becomes unavailable). Tests call with the
        default ``False`` to keep the oracle/fallback naive path.
        """
        if self._fp8_resident:  # fp8 SoA stacks were built by the loader
            return
        if self._int4_resident:  # packed int4 stacks were built by the loader
            return
        E = self.n_routed_local  # EP local shard (== n_routed when world=1)
        ref = self.experts[0]
        dev = ref.gate_up_proj.weight.device
        dtype = ref.gate_up_proj.weight.dtype
        two_I, K = ref.gate_up_proj.weight.shape  # [2I, K]
        Kd, I = ref.down_proj.weight.shape        # [K, I]

        w1 = torch.empty((E, two_I, K), dtype=dtype, device=dev)
        w2 = torch.empty((E, Kd, I), dtype=dtype, device=dev)
        for e in range(E):
            w1[e].copy_(self.experts[e].gate_up_proj.weight)  # [2I, K], NO transpose
            w2[e].copy_(self.experts[e].down_proj.weight)     # [K, I],  NO transpose

        # Non-persistent: derived from self.experts, not part of the state dict.
        self.register_buffer("w1", w1, persistent=False)
        self.register_buffer("w2", w2, persistent=False)
        self._stacked = True

        if free_experts:
            # Release the per-expert Linears now folded into w1/w2. Each layer
            # frees its experts as the next layer's w1/w2 is allocated, so the
            # caching allocator reuses the blocks and peak stays ≈1× experts
            # (DeepSeek-V2-Lite: ~29GB resident instead of ~58GB → fits 40GB).
            self.experts = None

    def attach_ep_dispatcher(self, dispatcher) -> None:
        """EP Phase 0: attach the process-wide ``EpDispatcher`` holder (from
        ``tnd._ep_ops.make_ep_dispatcher``). Called once post-load by the
        runner — the same attachment idiom as ``kv_cache._mla_runner``
        (``model_runner_base.py:187``). With no dispatcher attached (the
        default) the forward is byte-identical to the pre-EP path.

        In the TP+EP hybrid composition, this also records that the MoE layer
        must skip its own all-reduce because ``ep_combine`` already returns the
        complete routed sum across the TP/EP rank grid."""
        self._ep_dispatcher = dispatcher
        self._ep_hybrid = moe_ep_hybrid()

    def _fp8_scales(self):
        """``(w1_scale, w2_scale)`` when FP8-resident, else None → bf16 drivers."""
        return (self.w1_scale, self.w2_scale) if self._fp8_resident else None

    def _fp8_device_sync(self, x: torch.Tensor) -> None:
        """Move the fp8 SoA stacks to x's device when they disagree.

        The stacks are plain attributes (never Parameters/buffers — the
        meta-materialize sweep and ``model.to(dtype)`` must not touch them),
        so a post-load ``model.to(device)`` (the GLM-rig CPU-load discipline)
        leaves them behind. One-time, eager-only by construction: the first
        CUDA forward always precedes any graph capture, so by capture time
        the stacks are device-resident and this is a no-op branch."""
        if self._fp8_resident and self.w1.device != x.device:
            self.w1 = self.w1.to(x.device)
            self.w1_scale = self.w1_scale.to(x.device)
            self.w2 = self.w2.to(x.device)
            self.w2_scale = self.w2_scale.to(x.device)

    def _route(self, x: torch.Tensor, input_ids: torch.Tensor | None = None):
        """Shared router -> (topk_w, topk_idx), then (optional norm) -> scale.

        softmax/greedy (V2-Lite): fp32 softmax -> plain top-k. sigmoid/noaux_tc
        (V3, GLM-5.2): fp32 router GEMM + sigmoid -> top-k on the bias-corrected
        scores -> weights GATHERED FROM THE ORIGINAL sigmoid scores (bias used
        for selection only). Matches HF ``GlmMoeDsaTopkRouter`` /
        ``DeepseekV3TopkRouter`` for n_group=1, where the group mask is a no-op.

        On CUDA (``_fused_router``) everything after the router GEMM is one
        `tnd.kernels.moe_router_triton.router_topk` launch with the same math; its ids
        are int32 and come out in descending score order, lower id first on ties.
        """
        # The reference normalises unconditionally for every non-softmax scorer
        # (`if self.score_func != "softmax": weights /= weights.sum(...)`),
        # while TND keys off norm_topk_prob. Every shipped DeepSeek/GLM config
        # using a non-softmax scorer also sets norm_topk_prob=true, so the two
        # agree; refuse rather than silently diverge if one ever does not.
        if self.scoring_func != "softmax" and not self.norm_topk_prob:
            raise NotImplementedError(
                f"DeepseekMoE: scoring_func={self.scoring_func!r} with "
                f"norm_topk_prob=False is not implemented. The reference "
                f"normalises top-k weights unconditionally for every "
                f"non-softmax scorer, so honouring norm_topk_prob=False here "
                f"would route with weights the reference never produces."
            )
        if x.is_cuda and getattr(self, "_fused_router", False):
            from tnd.kernels.moe_router_triton import router_topk
            if self.scoring_func == "softmax":
                logits = self.gate(x)                           # [T, n_routed]
            else:
                # fp32 router GEMM, as in the eager arms below.
                logits = F.linear(x.to(torch.float32), self.gate.weight.to(torch.float32))
            return router_topk(
                logits, self.top_k, self.scoring_func,
                getattr(self.gate, "e_score_correction_bias", None),
                bool(self.norm_topk_prob), float(self.routed_scaling_factor), x.dtype)
        if self.scoring_func == "sqrtsoftplus":
            # DeepSeek-V4. Reference: DeepSeek-V4-Flash inference/model.py
            # Gate.forward -- `scores = F.softplus(scores).sqrt()` on the fp32
            # router logits, then the same bias-for-selection-only rule as
            # sigmoid/noaux_tc. Before this branch existed the value fell
            # through to the softmax arm below and routed to the WRONG experts
            # with no error.
            logits = F.linear(
                x.to(torch.float32), self.gate.weight.to(torch.float32),
            )                                                   # [T, n_routed] fp32
            scores = F.softplus(logits).sqrt()
            bias = getattr(self.gate, "e_score_correction_bias", None)
            corrected = scores if bias is None else scores + bias.to(torch.float32)
            if self.hash_routing:
                # HASH ROUTING (V4's first `num_hash_layers` MoE layers).
                # Reference: inference/model.py Gate.forward --
                #     indices = self.tid2eid[input_ids]
                # The expert set is a per-token-id LOOKUP, not a top-k. Note
                # what does NOT change: the router GEMM still runs and the
                # WEIGHTS are still gathered from the scores at those indices.
                # Only the SELECTION is predetermined.
                #
                # Hash layers also carry NO bias in the reference (`self.bias =
                # None` when `self.hash`), which is why `corrected` is unused
                # here -- selection does not consult scores at all.
                if input_ids is None:
                    raise RuntimeError(
                        "DeepseekMoE: hash routing needs input_ids, and none "
                        "were threaded into this layer's forward. The first "
                        f"{self.num_hash_layers} MoE layers select experts from "
                        "a [vocab_size, top_k] token-id table, so without the "
                        "ids there is no selection to make -- and falling back "
                        "to top-k would route to different experts than the "
                        "reference with no error."
                    )
                topk_idx = self.tid2eid[input_ids.reshape(-1)].to(torch.int64)
            else:
                topk_idx = torch.topk(
                    corrected, self.top_k, dim=-1, sorted=False,
                )[1]                                            # [T, k]
            topk_w = scores.gather(-1, topk_idx)                # [T, k] fp32
        elif self.scoring_func == "sigmoid":
            # fp32 router GEMM (GLM `moe_router_dtype="float32"`; HF casts both
            # operands before F.linear).
            logits = F.linear(
                x.to(torch.float32), self.gate.weight.to(torch.float32),
            )                                                   # [T, n_routed] fp32
            scores = logits.sigmoid()
            corrected = scores + self.gate.e_score_correction_bias.to(torch.float32)
            topk_idx = torch.topk(
                corrected, self.top_k, dim=-1, sorted=False,
            )[1]                                                # [T, k]
            topk_w = scores.gather(-1, topk_idx)                # [T, k] fp32
        else:
            logits = self.gate(x)                                   # [T, n_routed]
            scores = logits.softmax(dim=-1, dtype=torch.float32)    # fp32 router
            topk_w, topk_idx = torch.topk(scores, self.top_k, dim=-1)   # [T, k]
        if self.norm_topk_prob:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        topk_w = (topk_w * self.routed_scaling_factor).to(x.dtype)  # [T, k]
        return topk_w, topk_idx

    def _exchange(self, dispatcher, x, ids, w):
        """One EP exchange: dispatch, the per-slot expert GEMM, combine. Reported
        to the rank's exchange ledger (`tnd._ep_ledger`) around the two ops."""
        from tnd import _ep_ops
        from tnd.kernels.fused_moe_triton import fused_experts_slots
        self._ep_dtype = x.dtype
        _LEDGER.opened(self)
        recv_x, recv_w, recv_local_ids = _ep_ops.ep_dispatch(dispatcher, x, ids, w)
        packet_out = fused_experts_slots(
            recv_x, self.w1, self.w2, recv_w, recv_local_ids,
            scales=self._fp8_scales())
        out = _ep_ops.ep_combine(dispatcher, packet_out)
        _LEDGER.closed(self)
        return out

    def ep_dummy_exchange(self, pad: int) -> None:
        """One dummy exchange of ``pad`` inert rows (zero activations, zero
        routing weight, `ep_pad_dispatch_rows`), for `tnd._ep_ledger.drain`: an
        exchange a failed forward still owed its peers. Same M as the real
        forward's dispatch, which carries the convoy's T_group rows."""
        from tnd.models.deepseek_v4_moe import ep_pad_dispatch_rows
        dev = self.gate.weight.device
        dt = getattr(self, "_ep_dtype", torch.bfloat16)
        k = int(self.top_k)
        x, ids, w = ep_pad_dispatch_rows(
            torch.zeros(0, self.hidden_size, device=dev, dtype=dt),
            torch.zeros(0, k, device=dev, dtype=torch.int32),
            torch.zeros(0, k, device=dev, dtype=torch.float32), int(pad), self.n_routed)
        self._ensure_stacked()
        self._fp8_device_sync(x)
        self._exchange(self._ep_dispatcher, x.contiguous(), ids.contiguous(), w.contiguous())

    def ep_exchange_refusal(self) -> str | None:
        """Why this layer's exchanges cannot be drained after an out-of-memory,
        or None. The drain issues the Phase 0 exchange only."""
        if self._ep_hybrid:
            return "the TP+EP hybrid adds tensor-parallel collectives the ledger does not count"
        if not self._use_fused:
            return "TND_DISABLE_FUSED_MOE: the unfused MoE path does not exchange"
        if self._int4_resident:
            return "packed-int4 experts have no expert-parallel arm"
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [T, hidden]
        topk_w, topk_idx = self._route(x)
        if self._use_fused and x.is_cuda:
            # Lazy one-time stack (mirrors DeepSeekMLA._ensure_absorbed): the
            # loader never calls process_weights_after_loading, so stack on the
            # first CUDA forward — which always runs eager (prefill / graph
            # warmup) before any capture, so _stacked is True by capture time.
            self._ensure_stacked()
            self._fp8_device_sync(x)
            dispatcher = self._ep_dispatcher
            if dispatcher is not None:
                # EP Phase 0: dispatch -> per-slot expert GEMM -> combine. The
                # two op calls + the Triton launch are the ONLY per-layer
                # additions; casts are per the op contract (int32/fp32,
                # contiguous — no-ops on already-conforming tensors). At EP=1
                # this SAME path runs with the collective degenerated to a
                # local permute copy — no branch.
                if self._int4_resident:
                    raise RuntimeError(
                        "DeepseekMoE: expert parallelism has no packed-int4 "
                        "arm. `fused_experts_slots` indexes dense [E, N, K] "
                        "stacks and this layer holds [E, N, K/8] int32 -- the "
                        "shapes are legal to index and the result would be "
                        "silently wrong. Remedy: run this model with TP "
                        "(unset TND_EP_WORLD_SIZE), or add a w4a16 arm to "
                        "fused_experts_slots."
                    )
                out = self._exchange(dispatcher, x, topk_idx.to(torch.int32).contiguous(),
                                     topk_w.to(torch.float32).contiguous())
            elif self.ep_world > 1:
                # A partial shard never runs (EP rule 3): env sharded the
                # experts but nothing attached a dispatcher — the fused GEMM
                # would index this rank's [E_loc] stacks with GLOBAL expert
                # ids. Fail loud, never silently mis-route.
                raise RuntimeError(
                    f"DeepseekMoE: TND_EP_WORLD_SIZE={self.ep_world} shards "
                    "the experts but no EpDispatcher is attached. Attach one "
                    "via attach_ep_dispatcher (runner init) or unset "
                    "TND_EP_WORLD_SIZE."
                )
            elif self._int4_resident:
                # Packed int4 experts: the stacks are [E, N, K/8] int32 and
                # there is no dense w1/w2 to hand `fused_experts`. Decoding
                # them would be 1.89 TiB for Kimi against a 1.13-1.44 TiB
                # node, so the nibbles are decoded in-register instead.
                from tnd.kernels.fused_moe_triton import fused_experts_w4a16
                out = fused_experts_w4a16(
                    x, self.w1_packed, self.w1_scale,
                    self.w2_packed, self.w2_scale,
                    topk_w, topk_idx.to(torch.int32),
                    group_size=self._int4_group_size)
            else:
                from tnd.kernels.fused_moe_triton import fused_experts
                out = fused_experts(
                    x, self.w1, self.w2, topk_w, topk_idx.to(torch.int32),
                    scales=self._fp8_scales())
        else:
            out = self._forward_naive(x, topk_w, topk_idx)
        if self.shared_experts is not None:
            out = out + self.shared_experts(x)
        if self._tp_all_reduce is not None and not self._ep_hybrid:
            # TP Phase 0 (non-hybrid): routed experts are column-parallel
            # (w1/gate_up) and row-parallel (w2/down); the shared experts are
            # also sharded. The combined output is a partial sum over the TP
            # group. In the TP+EP hybrid, ``ep_combine`` already returns the
            # complete routed sum and shared experts stay replicated, so no
            # MoE-layer all-reduce is needed.
            out = self._tp_all_reduce(self._tp_group, out)
        return out

    def _forward_naive(self, x, topk_w, topk_idx) -> torch.Tensor:
        """Per-expert gather loop (the correct, unoptimized reference path).

        Router is computed once in ``forward`` and threaded in; this only does
        the expert dispatch. No ``.item()`` host sync; idle experts compute on a
        zero-row tensor → no-op. The shared-experts add is done by ``forward``.
        """
        if self._fp8_resident:
            raise RuntimeError("DeepseekMoE: no naive path for FP8-resident experts.")
        if self._int4_resident:
            raise RuntimeError(
                "DeepseekMoE: no naive path for int4-resident experts; the "
                "per-expert Linears were never materialized. The CPU oracle "
                "is tnd.kernels.int4_moe_quant.w4a16_moe_reference."
            )
        if self.ep_world > 1:
            # A partial shard never runs (EP rule 3): this rank holds only the
            # local expert slice, so the naive loop cannot produce correct
            # output for non-local expert ids. Fail loud.
            raise RuntimeError(
                f"DeepseekMoE: the naive per-expert path cannot run an EP "
                f"expert shard (TND_EP_WORLD_SIZE={self.ep_world}); this rank "
                f"holds only experts [{self.ep_expert_offset}, "
                f"{self.ep_expert_offset + self.n_routed_local}). Run the "
                "fused path with an EpDispatcher attached."
            )
        out = torch.zeros_like(x)
        for e in range(self.n_routed):
            sel = topk_idx == e                                 # [T, k] bool
            tok = sel.any(dim=-1)                                # [T] tokens routed to e
            w = (topk_w * sel).sum(dim=-1)[tok].unsqueeze(-1)    # [n_e, 1]
            out[tok] = out[tok] + self.experts[e](x[tok]) * w    # no-op when n_e==0
        return out


class DeepSeekMLA(nn.Module):
    """Multi-head Latent Attention.

    Owns the latent K/V projection (``kv_a_proj_with_mqa`` + ``kv_a_layernorm`` +
    ``kv_b_proj``) and the query projection (direct ``q_proj`` when
    ``q_lora_rank`` is None, else ``q_a_proj`` + ``q_a_layernorm`` + ``q_b_proj``).
    RoPE applies only to the ``qk_rope_head_dim`` (``R``) slice.

    ``process_weights_after_loading`` splits the loaded ``kv_b_proj`` into the
    decode-absorption tensors ``W_UK_T`` (H, P, Lkv) and ``W_UV`` (H, Lkv, V).
    """

    # TP Phase 0 glue point.
    _tp_group = None
    _tp_all_reduce = None

    def __init__(self, config: PretrainedConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads

        self.kv_lora_rank = config.kv_lora_rank          # Lkv
        self.qk_nope_head_dim = config.qk_nope_head_dim  # P
        self.qk_rope_head_dim = config.qk_rope_head_dim  # R
        self.v_head_dim = config.v_head_dim              # V
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim  # P+R=192
        self.latent_dim = self.kv_lora_rank + self.qk_rope_head_dim      # Lkv+R=576

        self.q_lora_rank = getattr(config, "q_lora_rank", None)

        H = self.num_heads
        Lkv = self.kv_lora_rank
        P = self.qk_nope_head_dim
        R = self.qk_rope_head_dim
        V = self.v_head_dim
        rms_eps = getattr(config, "rms_norm_eps", 1e-6)

        # ---- Query projection: direct (V2-Lite) or LoRA (V2 / V3) ----
        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                self.hidden_size, H * self.q_head_dim, bias=False,
            )
        else:
            self.q_a_proj = nn.Linear(
                self.hidden_size, self.q_lora_rank, bias=False,
            )
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=rms_eps)
            self.q_b_proj = nn.Linear(
                self.q_lora_rank, H * self.q_head_dim, bias=False,
            )

        # ---- Latent K/V projection (MQA: one shared latent for all heads) ----
        # kv_a_proj_with_mqa: hidden -> (Lkv + R); split into compressed kv (Lkv)
        # and the RoPE key slice (R). kv_a_layernorm normalizes only the Lkv part.
        # This is the MQA latent and is replicated across TP ranks.
        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size, Lkv + R, bias=False,
        )
        self.kv_a_layernorm = RMSNorm(Lkv, eps=rms_eps)
        # kv_b_proj: Lkv -> H*(P + V). Split per head into W_UK (->P) and
        # W_UV (->V) in process_weights_after_loading.
        self.kv_b_proj = nn.Linear(
            Lkv, H * (P + V), bias=False,
        )

        self.o_proj = nn.Linear(H * V, self.hidden_size, bias=False)

        # ---- sm_scale: 1/sqrt(P+R), × mscale² when YaRN with mscale_all_dim ----
        # Design §7.1 BINDING. Pre-absorption head dim is P+R=192 (NOT Lkv).
        scaling = self.q_head_dim ** -0.5
        rope_scaling = getattr(config, "rope_scaling", None)
        if rope_scaling and rope_scaling.get("mscale_all_dim", 0):
            m = yarn_get_mscale(
                rope_scaling["factor"], rope_scaling["mscale_all_dim"],
            )
            scaling = scaling * m * m
        self.sm_scale = scaling

        # ---- Rotary on the R-dim pe slice only ----
        # v5-aware: GLM-5.2 carries theta=8e6 in `rope_parameters`, no attribute.
        rope_theta = _resolve_rope_theta(config)
        max_pos = getattr(config, "max_position_embeddings", 131072)
        # NOTE: DeepSeek's real YaRN rope_scaling carries a non-default mscale
        # convention; get_rope handles the cos/sin cache. The mscale_all_dim
        # term above is applied to sm_scale separately (it is the *logits*
        # temperature, distinct from the RoPE cos/sin mscale).
        self.rotary = get_rope(R, max_pos, rope_theta, rope_scaling)

        # Absorption tensors, filled by process_weights_after_loading. Until
        # then they are None; forward() lazily materializes them as a fallback
        # so the model is usable even if the loader does not call the hook.
        self.W_UK_T: torch.Tensor | None = None  # (H, P, Lkv)
        self.W_UV: torch.Tensor | None = None    # (H, Lkv, V)

        self.indexer_w: torch.Tensor | None = None
        self.indexer_b: torch.Tensor | None = None

        # DSA sparse attention: OFF by default, enabled via TND_ENABLE_DSA=1 or
        # by setting ``self.dsa_enabled = True`` directly (tests).
        self.dsa_enabled = os.environ.get("TND_ENABLE_DSA") == "1"
        self.dsa_top_k = getattr(config, "index_topk", 0)

    def _load_dsa_indexer(self, weights: dict[str, torch.Tensor], prefix: str = "") -> int:
        """Load this layer's DSA/CSA indexer weights. RETURNS THE COUNT LOADED.

        The count is the point. This used to return None, so a caller that
        NEEDS the indexer had no way to tell "loaded" from "the keys were not in
        this shard" -- and on a sharded checkpoint the second is the normal case
        for all but one shard. An architecture whose attention SELECTS with the
        indexer (DeepSeek-V4 CSA) cannot verify its own weights without this.
        """
        w_key = f"{prefix}indexer.weight"
        b_key = f"{prefix}indexer.bias"
        n = 0
        if w_key in weights:
            self.indexer_w = weights[w_key].cuda().to(torch.bfloat16)
            n += 1
        if b_key in weights:
            self.indexer_b = weights[b_key].cuda().to(torch.bfloat16)
            n += 1
        return n

    def process_weights_after_loading(self) -> None:
        """Split ``kv_b_proj`` into the absorbed decode tensors (design §7.1).

        HF ``nn.Linear.weight`` is ``[out, in] = [H*(P+V), Lkv]``. Reshape to
        ``[H, P+V, Lkv]`` (Lkv last), split the P+V axis into ``W_UK`` (P) and
        ``W_UV_r`` (V):

            W_UK_T = W_UK                 # (H, P, Lkv) — Lkv already last, NO transpose
            W_UV   = W_UV_r.transpose(1,2) # (H, Lkv, V) — swap V<->Lkv
        """
        H = self.num_heads
        P = self.qk_nope_head_dim
        V = self.v_head_dim
        Lkv = self.kv_lora_rank
        W = self._absorbable_kv_b_weight().view(H, P + V, Lkv)  # [H, P+V, Lkv]
        W_UK, W_UV_r = W.split([P, V], dim=1)                # [H,P,Lkv], [H,V,Lkv]
        W_UK_T = W_UK.contiguous()                           # (H, P, Lkv)
        W_UV = W_UV_r.transpose(1, 2).contiguous()           # (H, Lkv, V)
        # REFILL IN PLACE WHEN THE SHAPES ALREADY MATCH. This method runs again
        # after the decode graphs are captured: serve.py calls `shard_for_tp` once
        # the runner is built, and `shard_for_tp` re-absorbs every layer. New
        # tensors there left every captured decode graph reading the freed old
        # ones, so with CUDA graphs on at TP>1 each token after the first came out
        # as token 0 ("!") while the eager path, reading the new tensors, was
        # right (DeepSeek-V2-Lite TP=2 on 2x RTX PRO 6000, 2026-12-16;).
        old_uk = getattr(self, "W_UK_T", None)
        old_uv = getattr(self, "W_UV", None)
        if (old_uk is not None and old_uv is not None
                and old_uk.shape == W_UK_T.shape and old_uv.shape == W_UV.shape
                and old_uk.dtype == W_UK_T.dtype and old_uv.dtype == W_UV.dtype
                and old_uk.device == W_UK_T.device and old_uv.device == W_UV.device):
            old_uk.copy_(W_UK_T)
            old_uv.copy_(W_UV)
        else:
            self.W_UK_T = W_UK_T
            self.W_UV = W_UV

    def _absorbable_kv_b_weight(self) -> torch.Tensor:
        """``kv_b_proj.weight`` as a dense float tensor the split can consume.

        MLA never runs a GEMM against ``kv_b_proj``. It splits the weight into
        ``W_UK_T``/``W_UV`` and contracts those with the latent directly, so a
        block-FP8-RESIDENT ``kv_b_proj`` has no kernel to feed: the e4m3 payload
        flows into ``torch.einsum`` and dies with

            RuntimeError: expected scalar type BFloat16 but found Float8_e4m3fn

        which names neither the weight, nor the layer, nor the reason.

        The loader already keeps this one weight off the resident path
        (``model_loader._DENSE_FP8_EXCLUDED_SUFFIXES``). That guard is a NAME
        match in another file, and it is the wrong place for the rule: rename
        the module, add a second absorbed projection, or reach the weight
        through any other path and it silently stops applying while the
        requirement -- *the absorption needs real floats* -- is unchanged. This
        states it where it is actually needed, so the loader exclusion becomes
        an optimisation (do not allocate the payload) rather than the thing
        correctness rests on.

        A resident payload is DEQUANTIZED with its own block grid, never cast.
        ``.to(bfloat16)`` on an e4m3 tensor silently drops the per-block scale
        and yields a plausible weight with wrong numbers -- strictly worse than
        the crash it would be replacing.
        """
        w = self.kv_b_proj.weight
        if w.dtype in (torch.bfloat16, torch.float16, torch.float32):
            return w

        scale = getattr(self.kv_b_proj, "weight_scale_inv", None)
        if scale is None:
            raise RuntimeError(
                f"MLA absorption: kv_b_proj.weight is {w.dtype} with no "
                f"weight_scale_inv sibling on {type(self.kv_b_proj).__name__}, "
                "so it cannot be dequantized. MLA absorbs this weight rather "
                "than running a GEMM against it, so a quantized payload here "
                "has no consumer at all."
            )

        # The tile size is NOT recoverable from the two shapes -- ceil-division
        # is not injective, so a wrong guess can round-trip and dequantize with
        # a silently misaligned grid. Use the one the resident path is built on
        # (`fp8_linear_triton.FP8_BLOCK`, which its kernel takes as a constexpr)
        # and CHECK the grid the checkpoint shipped actually matches it.
        from tnd.kernels.fp8_linear_module import FP8_BLOCK
        from tnd.model_loader import _dequant_fp8_block

        n, k = w.shape
        want = (-(-n // FP8_BLOCK), -(-k // FP8_BLOCK))
        if tuple(scale.shape) != want:
            raise RuntimeError(
                f"MLA absorption: kv_b_proj weight {tuple(w.shape)} needs a "
                f"{want[0]}x{want[1]} scale grid at block size {FP8_BLOCK}, but "
                f"the checkpoint shipped {tuple(scale.shape)}. Refusing to "
                "guess a tile size -- a misaligned grid dequantizes to "
                "plausible wrong numbers."
            )
        return _dequant_fp8_block(w, scale, FP8_BLOCK, FP8_BLOCK,
                                  torch.bfloat16)

    def _ensure_absorbed(self) -> None:
        if self.W_UK_T is None or self.W_UV is None:
            self.process_weights_after_loading()

    @staticmethod
    def _deinterleave_pe(x: torch.Tensor) -> torch.Tensor:
        """DeepSeek's pre-RoPE de-interleave of the pe slice.

        DeepSeek-V2/V3 ``apply_rotary_pos_emb`` reshapes the pe dims as
        ``view(..., d//2, 2).transpose(-1,-2).reshape(..., d)`` BEFORE the
        standard ``rotate_half`` RoPE — i.e. the q/kv weights emit pe in an
        INTERLEAVED layout ``[a0,b0,a1,b1,...]`` and the model de-interleaves to
        ``[a0,a1,...,b0,b1,...]`` so half-split RoPE pairs ``(a_i, b_i)``. TND's
        RoPE is half-split, so we must reproduce this de-interleave (the weights
        were trained for it); otherwise RoPE pairs the wrong elements and the
        attention is ~2/3-correct (q_pe is 64 of 192 q dims).
        """
        *pre, d = x.shape
        return x.reshape(*pre, d // 2, 2).transpose(-1, -2).reshape(*pre, d)

    def _rope_pe(self, pe: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to a [..., R] pe slice using the shared rotary module.

        The rotary's ``forward`` expects (q, k, positions) shaped
        ``[num_tokens, num_heads, head_dim]``; we feed the same pe tensor for
        both and keep the q output. ``pe`` is reshaped to a single-head layout.
        """
        # pe: [T, R] (key pe, MQA) or [T, H, R] (query pe). Normalize to
        # [T, h, R] with h>=1 for the rotary's per-head broadcast.
        if pe.dim() == 2:
            pe_h = pe.unsqueeze(1)                 # [T, 1, R]
            out, _ = self.rotary(pe_h, pe_h, positions)
            return out.squeeze(1)                  # [T, R]
        out, _ = self.rotary(pe, pe, positions)
        return out                                  # [T, H, R]

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: MLAPagedKVCache,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_decodes: int,
        num_prefills: int,
        max_seq_len: int = 0,
        spec_verify_paged: bool = False,
        host_qsl=None,
    ) -> torch.Tensor:
        """MLA attention.

        Decode rows ``[:num_decodes]`` -> absorbed MQA via
        ``kv_cache._mla_runner.run_only``; prefill rows ``[num_decodes:]`` ->
        materialized SDPA MHA. The latent (576) is written for ALL rows.
        """
        self._ensure_absorbed()
        num_tokens = hidden_states.shape[0]
        H = self.num_heads
        Lkv = self.kv_lora_rank
        P = self.qk_nope_head_dim
        R = self.qk_rope_head_dim
        V = self.v_head_dim

        # ---- Latent K/V: compressed kv (Lkv) + key-pe (R) for ALL tokens ----
        c = self.kv_a_proj_with_mqa(hidden_states)            # [T, Lkv+R]
        kv_c, k_pe = c.split([Lkv, R], dim=-1)                # [T, Lkv], [T, R]
        kv_c_n = self.kv_a_layernorm(kv_c)                    # [T, Lkv]
        k_pe_roped = self._rope_pe(self._deinterleave_pe(k_pe), positions)  # [T, R]

        # Latent written to cache = [normed compressed kv | roped key pe] (576).
        latent = torch.cat([kv_c_n, k_pe_roped], dim=-1)      # [T, Lkv+R]
        write_mla_kv_cache(self.layer_idx, kv_cache, latent, slot_mapping)

        # ---- Query: direct or LoRA -> [T, H, P+R], split nope/pe, RoPE pe ----
        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(num_tokens, H, self.q_head_dim)            # [T, H, P+R]
        q_nope, q_pe = q.split([P, R], dim=-1)                # [T,H,P], [T,H,R]
        q_pe = self._rope_pe(self._deinterleave_pe(q_pe), positions)  # [T, H, R]

        outputs: list[torch.Tensor] = []

        # ---- DECODE (absorbed MQA), rows [:num_decodes] ----
        if num_decodes > 0:
            qn_d = q_nope[:num_decodes]                       # [B, H, P]
            qpe_d = q_pe[:num_decodes]                        # [B, H, R]
            # Absorb W_UK: (H,B,P) x (H,P,Lkv) -> (H,B,Lkv) -> (B,H,Lkv).
            ql_nope = torch.bmm(qn_d.transpose(0, 1), self.W_UK_T)
            ql_nope = ql_nope.transpose(0, 1).contiguous()    # (B, H, Lkv)
            assert ql_nope.shape[-1] == Lkv, (
                f"MLA absorption produced last-dim {ql_nope.shape[-1]} != "
                f"kv_lora_rank={Lkv} in layer {self.layer_idx}"
            )
            mla_runner = getattr(kv_cache, "_mla_runner", None)
            if mla_runner is None:
                raise RuntimeError(
                    f"MLA decode in layer {self.layer_idx} requires "
                    f"kv_cache._mla_runner (FlashInferMLADecodeRunner); none "
                    f"attached. Build via model_runner_base on a CUDA device "
                    f"with FlashInfer MLA support."
                )
            # run_only returns latent-space output (B, H, Lkv).
            o_latent = mla_runner.run_only(
                ql_nope, qpe_d, kv_cache, self.layer_idx,
            )                                                  # (B, H, Lkv)
            # Absorb W_UV: (H,B,Lkv) x (H,Lkv,V) -> (H,B,V) -> (B,H,V).
            o_dec = torch.bmm(o_latent.transpose(0, 1), self.W_UV)
            o_dec = o_dec.transpose(0, 1)                      # (B, H, V)
            outputs.append(o_dec)

        # ---- PREFILL, rows [num_decodes:] ----
        # Two arms. When a row carries a cached prefix (kv_len > q_len) the
        # materialized-SDPA arms are WRONG, not merely slow: they attend only
        # this step's tokens and silently drop the prefix. The paged arm reads
        # the latent cache, so it sees prefix + current tokens.
        if num_prefills > 0:
            self._ensure_absorbed()
            q_nope_p = q_nope[num_decodes:]                   # [Tp, H, P]
            q_pe_p = q_pe[num_decodes:]                       # [Tp, H, R]

            # NAME THE OPERAND, FOR BOTH ARMS. A resident `kv_b_proj` puts an
            # e4m3 payload in W_UK_T, and torch then reports only
            # "expected BFloat16 but found Float8_e4m3fn" -- no tensor, no layer,
            # no cause. That cost a full model load per guess to localise.
            #
            # The check sits ABOVE the paged/SDPA branch on purpose: the paged
            # arm folds W_UK_T into q with bmm and the SDPA arm contracts it with
            # einsum, so both fail the same way. Guarding only the einsum -- where
            # the fault was first seen -- would leave the newer arm exposed.
            _f = (torch.bfloat16, torch.float16, torch.float32)
            if kv_c_n.dtype not in _f or self.W_UK_T.dtype not in _f:
                raise RuntimeError(
                    f"MLA prefill (layer {self.layer_idx}): absorption operands "
                    f"must be float -- kv_c_n={kv_c_n.dtype} (from "
                    f"kv_a_proj_with_mqa/kv_a_layernorm), W_UK_T="
                    f"{self.W_UK_T.dtype} (from kv_b_proj, "
                    f"{type(self.kv_b_proj).__name__})."
                )

            mla_runner_p = getattr(kv_cache, "_mla_runner", None)
            use_paged_prefill = (
                mla_runner_p is not None
                and hasattr(mla_runner_p, "prefill_plan_valid")
                and mla_runner_p.prefill_plan_valid()
            )
            if spec_verify_paged:
                if self.dsa_enabled and self.dsa_top_k > 0:
                    raise RuntimeError(
                        f"DeepSeek MLA speculative verify (layer {self.layer_idx}) is "
                        "not supported when DSA sparse attention is enabled"
                    )
                if not use_paged_prefill and q_nope_p.is_cuda:
                    raise RuntimeError(
                        f"DeepSeek MLA speculative verify on CUDA (layer {self.layer_idx}) "
                        "requires kv_cache._mla_runner with a valid prefill plan "
                        "(prepare_prefill); refusing prefix-blind SDPA fallback"
                    )

            if use_paged_prefill:
                # Absorbed MLA, same identity as decode: folding W_UK into q
                # turns attention into MQA over the 512-wide latent, which the
                # wrapper serves at any query length. No per-head k_nope/v
                # materialization — that is the expensive part of the SDPA arms
                # and the paged arm does not need it.
                ql_nope_p = torch.bmm(q_nope_p.transpose(0, 1), self.W_UK_T)
                ql_nope_p = ql_nope_p.transpose(0, 1).contiguous()  # [Tp,H,Lkv]
                o_lat_p = mla_runner_p.run_prefill_only(
                    ql_nope_p, q_pe_p, kv_cache, self.layer_idx,
                )                                                    # [Tp,H,Lkv]
                o_pre = torch.bmm(o_lat_p.transpose(0, 1), self.W_UV)
                o_pre = o_pre.transpose(0, 1)                        # [Tp,H,V]
            elif spec_verify_paged:
                o_pre = self._prefill_paged_absorbed_cpu(
                    q_nope_p, q_pe_p, kv_cache, block_table, seq_lens,
                    query_start_loc, num_decodes, num_prefills,
                    host_qsl=host_qsl,
                )
            else:
                # Materialize per-head k_nope (W_UK) and v (W_UV) from normed
                # kv_c. Correct only when every prefill row brought all of its
                # own KV this step.
                kv_c_n_p = kv_c_n[num_decodes:]               # [Tp, Lkv]
                k_pe_p = k_pe_roped[num_decodes:]             # [Tp, R]

                # k_nope[t,h,p] = sum_l kv_c_n[t,l] * W_UK_T[h,p,l]
                k_nope = torch.einsum("tl,hpl->thp", kv_c_n_p, self.W_UK_T)  # [Tp,H,P]
                # v[t,h,v] = sum_l kv_c_n[t,l] * W_UV[h,l,v]
                v = torch.einsum("tl,hlv->thv", kv_c_n_p, self.W_UV)        # [Tp,H,V]

                # k = [k_nope | k_pe broadcast across H heads] -> [Tp,H,P+R=192].
                k_pe_b = k_pe_p.unsqueeze(1).expand(-1, H, -1)              # [Tp,H,R]
                k = torch.cat([k_nope, k_pe_b], dim=-1)                     # [Tp,H,192]
                q_full = torch.cat([q_nope_p, q_pe_p], dim=-1)              # [Tp,H,192]

                prefill_qsl = (
                    query_start_loc[num_decodes:] - query_start_loc[num_decodes]
                )
                if self.dsa_enabled and self.dsa_top_k > 0:
                    o_pre = self._prefill_sdpa_sparse(
                        q_full, k, v, prefill_qsl, num_prefills, self.dsa_top_k,
                    )
                elif mla_chunk_prefill():
                    o_pre = self._prefill_sdpa_chunked(
                        q_full, k, v, prefill_qsl, num_prefills,
                    )
                else:
                    o_pre = self._prefill_sdpa(q_full, k, v, prefill_qsl, num_prefills)

            outputs.append(o_pre)                                       # [Tp,H,V]

        attn_output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)  # [T, H, V]
        if attn_output.shape[0] != num_tokens:
            raise RuntimeError(
                f"MLA attn_output row mismatch in layer {self.layer_idx}: "
                f"got {attn_output.shape[0]} rows, expected num_tokens="
                f"{num_tokens} (num_decodes={num_decodes}, "
                f"num_prefills={num_prefills})"
            )
        out = self.o_proj(attn_output.reshape(num_tokens, H * V))
        if self._tp_all_reduce is not None:
            # TP Phase 0: o_proj is row-parallel over the local head slice, so
            # its output is a partial sum across ranks.
            out = self._tp_all_reduce(self._tp_group, out)
        return out

    def _prefill_paged_absorbed_cpu(
        self,
        q_nope_p: torch.Tensor,          # [Tp, H, P]
        q_pe_p: torch.Tensor,            # [Tp, H, R]
        kv_cache: MLAPagedKVCache,
        block_table: torch.Tensor,       # [num_reqs, max_blocks_per_seq]
        seq_lens: torch.Tensor,          # [num_reqs] FULL paged length
        query_start_loc: torch.Tensor,   # [num_reqs + 1]
        num_decodes: int,
        num_prefills: int,
        *,
        host_qsl=None,
    ) -> torch.Tensor:
        """Exact CPU absorbed MLA paged-prefill reference for speculative verify.

        Reads the full paged latent cache (``ckv_cache`` + ``kpe_cache``) up to
        each row's ``seq_lens[i]`` and applies end-aligned causal masking so
        verify query position ``r`` attends ``[0 .. (seq_len - q_len) + r]``.
        Mathematically identical to ``BatchMLAPagedAttentionWrapper(causal=True)``.
        """
        ql_nope_p = torch.bmm(q_nope_p.transpose(0, 1), self.W_UK_T)
        ql_nope_p = ql_nope_p.transpose(0, 1).contiguous()     # [Tp, H, Lkv]
        ckv_cache = kv_cache.ckv_cache(self.layer_idx)         # [num_blocks, B, Lkv]
        kpe_cache = kv_cache.kpe_cache(self.layer_idx)         # [num_blocks, B, R]
        block_size = int(kv_cache.block_size)

        qsl = host_qsl if host_qsl is not None else query_start_loc.tolist()
        tok_base = int(qsl[num_decodes])
        acc_dtype = (
            q_nope_p.dtype if q_nope_p.dtype in (torch.float32, torch.float64)
            else torch.float32
        )
        out_lat = ql_nope_p.new_empty(
            (q_nope_p.shape[0], self.num_heads, self.kv_lora_rank)
        )
        for row_idx in range(num_decodes, num_decodes + num_prefills):
            lo = int(qsl[row_idx]) - tok_base
            hi = int(qsl[row_idx + 1]) - tok_base
            q_len = hi - lo
            if q_len <= 0:
                continue
            kv_len = int(seq_lens[row_idx].item())
            if kv_len < q_len:
                raise RuntimeError(
                    f"MLA paged verify (layer {self.layer_idx}, row {row_idx}): "
                    f"seq_len={kv_len} < q_len={q_len}"
                )
            pos = torch.arange(kv_len, dtype=torch.long, device=ckv_cache.device)
            blk_ids = block_table[row_idx, pos // block_size].to(torch.long)
            offs = pos % block_size
            c_kv = ckv_cache[blk_ids, offs].to(acc_dtype)      # [kv_len, Lkv]
            k_pe = kpe_cache[blk_ids, offs].to(acc_dtype)      # [kv_len, R]

            qn_i = ql_nope_p[lo:hi].to(acc_dtype)              # [q_len, H, Lkv]
            qp_i = q_pe_p[lo:hi].to(acc_dtype)                 # [q_len, H, R]
            scores = (
                torch.einsum("qhl,kl->qhk", qn_i, c_kv)
                + torch.einsum("qhr,kr->qhk", qp_i, k_pe)
            ) * self.sm_scale                                  # [q_len, H, kv_len]

            prefix_len = kv_len - q_len
            q_pos = (
                torch.arange(q_len, dtype=torch.long, device=scores.device).unsqueeze(-1)
                + prefix_len
            )
            k_pos = torch.arange(kv_len, dtype=torch.long, device=scores.device).unsqueeze(0)
            scores = scores.masked_fill((k_pos > q_pos).unsqueeze(1), float("-inf"))

            weights = F.softmax(scores, dim=-1, dtype=acc_dtype)
            out_lat[lo:hi] = torch.einsum("qhk,kl->qhl", weights, c_kv).to(out_lat.dtype)

        o_pre = torch.bmm(out_lat.transpose(0, 1), self.W_UV)
        return o_pre.transpose(0, 1)                           # [Tp, H, V]

    def _prefill_sdpa_chunked(
        self,
        q: torch.Tensor,    # [Tp, H, 192]
        k: torch.Tensor,    # [Tp, H, 192]
        v: torch.Tensor,    # [Tp, H, V]
        query_start_loc: torch.Tensor,  # [num_prefills + 1] relative
        num_prefills: int,
        chunk: int | None = None,
    ) -> torch.Tensor:
        """Per-sequence causal SDPA with chunked KV materialization.

        Numerically identical to :func:`_prefill_sdpa` (online softmax), but
        the KV tensors are consumed one window at a time so peak prefill
        activation memory scales with ``chunk`` rather than the full sequence
        length. Default chunk is 2048; override via ``TND_MLA_CHUNK_PREFILL_SIZE``.
        Returns ``[Tp, H, V]``.
        """
        if chunk is None:
            chunk = int(os.environ.get("TND_MLA_CHUNK_PREFILL_SIZE", "2048"))
        if chunk <= 0:
            raise ValueError(f"TND_MLA_CHUNK_PREFILL_SIZE must be > 0, got {chunk}")

        out = q.new_empty((q.shape[0], self.num_heads, self.v_head_dim))
        qsl = query_start_loc.tolist()
        for i in range(num_prefills):
            lo = int(qsl[i])
            hi = int(qsl[i + 1])
            if hi <= lo:
                continue
            qi = q[lo:hi]          # [s, H, D]
            ki = k[lo:hi]          # [s, H, D]
            vi = v[lo:hi]          # [s, H, V]
            s = hi - lo

            # Running online-softmax accumulators across KV chunks, ALWAYS IN
            # FP32 regardless of the activation dtype.
            #
            # These are summed once per chunk, so at 32k context and chunk 2048
            # every element is accumulated 16 times. In bf16 (8-bit mantissa)
            # that rounding compounds: measured against an fp64 reference on the
            # 128-token parity fixture, bf16 accumulators put the chunked path
            # at 1.76e-2 max error versus 1.01e-2 for unchunked -- i.e. chunking
            # made the answer WORSE, which is not a trade anyone asked for.
            # Accumulating in fp32 and casting once at the end costs
            # s x H x (2 + V) fp32 elements per sequence and removes the gap.
            # Same reason FlashAttention keeps its softmax state in fp32.
            # PROMOTE, never demote: fp64 in must accumulate in fp64, or the
            # exact-arithmetic parity test silently drops from 9e-16 to 4e-07
            # and stops being able to see an algorithmic error at all.
            acc_dtype = (
                qi.dtype if qi.dtype in (torch.float32, torch.float64)
                else torch.float32
            )
            acc_m = torch.full(
                (s, self.num_heads), -float("inf"),
                dtype=acc_dtype, device=qi.device,
            )
            acc_l = torch.zeros(
                (s, self.num_heads), dtype=acc_dtype, device=qi.device,
            )
            acc_o = torch.zeros(
                (s, self.num_heads, self.v_head_dim),
                dtype=acc_dtype, device=qi.device,
            )

            for c_start in range(0, s, chunk):
                c_end = min(c_start + chunk, s)
                kc = ki[c_start:c_end]   # [c, H, D]
                vc = vi[c_start:c_end]   # [c, H, V]
                c_len = c_end - c_start

                # Only queries at position >= c_start attend to this chunk.
                q_active = qi[c_start:]  # [s - c_start, H, D]
                # CUDA does a bf16 matmul on tensor cores and ACCUMULATES IN
                # FP32; CPU rounds the whole dot product to bf16. Measured on a
                # 512-element dot: CUDA-equivalent 44.022377 vs CPU bf16
                # 44.000000, an error of 2.2e-2 -- larger than the attention
                # output's own ulp. Promoting the operands on CPU costs
                # s x H x 192 fp32 elements, ~10x smaller than the [s,H,chunk]
                # score block this whole path exists to bound, and leaves the
                # GPU hot path in bf16 where the hardware already does the
                # right thing.
                qk_dtype = qi.dtype if qi.is_cuda else acc_dtype
                scores = torch.einsum(
                    "qhd,chd->qhc",
                    q_active.to(qk_dtype), kc.to(qk_dtype),
                ) * self.sm_scale       # [s - c_start, H, c_len]

                # Causal mask within the active slice: column (kv index) > row
                # (query index) is future. ``row`` is query offset within the
                # active slice, ``col`` is offset within the chunk.
                if c_len > 1:
                    s_active = scores.shape[0]
                    row = torch.arange(
                        s_active, dtype=torch.int64, device=scores.device,
                    ).unsqueeze(-1)
                    col = torch.arange(
                        c_len, dtype=torch.int64, device=scores.device,
                    ).unsqueeze(0)
                    causal_mask = col > row  # [s_active, c_len]
                    scores = scores.masked_fill(
                        causal_mask.unsqueeze(1).expand(-1, scores.shape[1], -1),
                        float("-inf"),
                    )

                m_c = scores.max(dim=-1).values.to(acc_dtype)  # [s-c_start, H]
                p_c = torch.exp(scores.to(acc_dtype) - m_c.unsqueeze(-1))
                l_c = p_c.sum(dim=-1)                       # [s - c_start, H]
                o_c = torch.einsum(
                    "qhc,chv->qhv", p_c, vc.to(acc_dtype),
                )                                            # [s - c_start, H, V]

                m_prev = acc_m[c_start:]
                m_new = torch.maximum(m_prev, m_c)
                exp_prev = torch.exp(m_prev - m_new)
                exp_cur = torch.exp(m_c - m_new)

                acc_l[c_start:] = acc_l[c_start:] * exp_prev + l_c * exp_cur
                acc_o[c_start:] = (
                    acc_o[c_start:] * exp_prev.unsqueeze(-1)
                    + o_c * exp_cur.unsqueeze(-1)
                )
                acc_m[c_start:] = m_new

            # acc_l is always > 0 because every query attends to at least
            # itself, so the clamp is belt-and-braces rather than load-bearing.
            # One cast back to the activation dtype, after the divide.
            out[lo:hi] = (
                acc_o / acc_l.unsqueeze(-1).clamp(min=1e-6)
            ).to(out.dtype)
        return out

    def _prefill_sdpa(
        self,
        q: torch.Tensor,    # [Tp, H, 192]
        k: torch.Tensor,    # [Tp, H, 192]
        v: torch.Tensor,    # [Tp, H, V]
        query_start_loc: torch.Tensor,  # [num_prefills + 1] relative
        num_prefills: int,
    ) -> torch.Tensor:
        """Per-sequence causal SDPA with unequal qk(192) vs v(V) head dims.

        ``F.scaled_dot_product_attention`` supports ``Ev != E`` (its value head
        dim may differ from the qk head dim), so no flash_attn_varlen (which
        requires equal dims). Sliced per sequence via the relative
        ``query_start_loc`` CSR offsets. Returns ``[Tp, H, V]``.
        """
        out = q.new_empty((q.shape[0], self.num_heads, self.v_head_dim))
        qsl = query_start_loc.tolist()
        for i in range(num_prefills):
            lo = int(qsl[i])
            hi = int(qsl[i + 1])
            if hi <= lo:
                continue
            # [seq, H, D] -> [H, seq, D] for SDPA (batch dim = heads).
            qi = q[lo:hi].transpose(0, 1)         # [H, s, 192]
            ki = k[lo:hi].transpose(0, 1)         # [H, s, 192]
            vi = v[lo:hi].transpose(0, 1)         # [H, s, V]
            oi = F.scaled_dot_product_attention(
                qi, ki, vi, is_causal=True, scale=self.sm_scale,
            )                                      # [H, s, V]
            out[lo:hi] = oi.transpose(0, 1)        # [s, H, V]
        return out

    def _prefill_sdpa_sparse(
        self,
        q: torch.Tensor,    # [Tp, H, 192]
        k: torch.Tensor,    # [Tp, H, 192]
        v: torch.Tensor,    # [Tp, H, V]
        query_start_loc: torch.Tensor,  # [num_prefills + 1] relative
        num_prefills: int,
        top_k: int,
        q_tile: int | None = None,
    ) -> torch.Tensor:
        """Per-sequence DSA prefill: attend only the top-``top_k`` KV slots.

        For every (query, head) :func:`_dsa_scores_and_index` ranks the
        causally legal KV positions and keeps the best ``top_k``; every other
        position is masked to ``-inf`` before the softmax. This is the DSA
        path; it is only reached when ``self.dsa_enabled`` is True. Returns
        ``[Tp, H, V]``.

        Two things this deliberately does NOT do:

        * **It does not gather the selected K/V** into a dense
          ``[H, s, top_k, D]`` buffer. On GLM-5.2 (``H=64``, ``index_topk=2048``,
          ``D=256``) a 5,481-token prompt makes that buffer 368 TB. Masking the
          score row costs ``H x s x s`` instead and gives the same answer.
        * **It does not save FLOPs.** Picking the top ``top_k`` of ``s``
          positions means scoring all ``s`` of them, so the matmul is the dense
          one. DSA changes WHICH positions reach the softmax — GLM-5.2 was
          trained that way — it is not a throughput optimisation.

        Queries are scored in tiles so peak memory follows
        ``TND_DSA_SCORE_BUDGET_MB`` rather than ``s``; see
        :func:`_dsa_query_tile`. ``q_tile`` overrides it (tests).
        """
        out = q.new_empty((q.shape[0], self.num_heads, self.v_head_dim))
        qsl = query_start_loc.tolist()
        H = self.num_heads
        for i in range(num_prefills):
            lo = int(qsl[i])
            hi = int(qsl[i + 1])
            if hi <= lo:
                continue
            # HEAD-MAJOR, and that is the whole trick. _dsa_scores_and_index
            # reads the last two dims as (sequence, head_dim), so the head axis
            # has to lead. Handing it the token-major [s, H, D] slice makes it
            # rank HEADS against each other and hand back head ids where KV
            # positions belong.
            qh = q[lo:hi].transpose(0, 1)   # [H, s, D]
            kh = k[lo:hi].transpose(0, 1)   # [H, s, D]
            vh = v[lo:hi].transpose(0, 1)   # [H, s, V]
            s = qh.shape[1]
            # Promote, never demote: an fp64 parity fixture must not have its
            # softmax silently rounded to fp32. Mirrors _prefill_sdpa_chunked.
            acc_dtype = (
                qh.dtype if qh.dtype in (torch.float32, torch.float64)
                else torch.float32
            )
            tile = q_tile if q_tile is not None else _dsa_query_tile(H, s)
            for t0 in range(0, s, tile):
                t1 = min(t0 + tile, s)
                qt = qh[:, t0:t1]                                # [H, Tq, D]
                scores, idx = _dsa_scores_and_index(
                    qt, kh, top_k, causal=True, q_offset=t0,
                )                                   # [H,Tq,s], [H,Tq,kk]
                # Drop everything the index did not select. `scores` already
                # carries the causal -inf, so a selected-but-future position —
                # only reachable when top_k exceeds the legal count for that
                # row — still contributes exactly zero.
                keep = torch.zeros_like(scores, dtype=torch.bool)
                keep.scatter_(-1, idx, True)
                scores = (scores * self.sm_scale).masked_fill(
                    ~keep, float("-inf"),
                )
                weights = F.softmax(
                    scores, dim=-1, dtype=acc_dtype,
                ).to(qt.dtype)
                # [H,Tq,s] x [H,s,V] -> [H,Tq,V], back to token-major.
                out[lo + t0:lo + t1] = torch.einsum(
                    "hts,hsv->htv", weights, vh,
                ).transpose(0, 1)
        return out


class DeepseekDecoderLayer(nn.Module):
    """One DeepSeek decoder layer: MLA self-attention + (dense | MoE-stub) FFN.

    ``first_k_dense_replace`` layers use a plain dense MLP; the rest use the
    MoE-as-dense stub (design §3.5). Residual threading mirrors ``llama.py``.
    """

    def __init__(self, config: PretrainedConfig, layer_idx: int):
        super().__init__()
        self.self_attn = DeepSeekMLA(config, layer_idx)

        first_k_dense = getattr(config, "first_k_dense_replace", 0)
        n_routed = getattr(config, "n_routed_experts", None)
        is_moe_layer = (
            n_routed is not None and layer_idx >= first_k_dense
        )
        if is_moe_layer:
            self.mlp = DeepseekMoE(config, layer_idx=layer_idx)
        else:
            self.mlp = DeepseekV2MLP(config)

        rms_eps = getattr(config, "rms_norm_eps", 1e-6)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=rms_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=rms_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        kv_cache: MLAPagedKVCache,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_decodes: int,
        num_prefills: int,
        max_seq_len: int = 0,
        spec_verify_paged: bool = False,
        host_qsl=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        attn_kw = (
            {"spec_verify_paged": True, "host_qsl": host_qsl}
            if spec_verify_paged else {}
        )
        hidden_states = self.self_attn(
            hidden_states, positions, kv_cache, slot_mapping,
            block_table, seq_lens, query_start_loc,
            num_decodes, num_prefills, max_seq_len,
            **attn_kw,
        )

        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual,
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class TndDeepseekV2ForCausalLM(nn.Module):
    """DeepSeek-V2 / V2-Lite / V3 / R1 with MLA paged attention for TND.

    Same forward contract as ``TndLlamaForCausalLM.forward``. Speculative
    verify rows route through absorbed MLA paged-prefill in one forward when
    DSA sparse attention is off (``_verifies_in_one_forward``). ``handles_spec_verify``
    remains ``False`` because DeepSeek-V2/V3/R1 has no MTP drafting block.
    """

    # TP Phase 0 glue points. Class-level ``None`` keeps the single-GPU path
    # byte-identical when no TpGroup is attached.
    _tp_group = None
    _tp_all_reduce = None
    _tp_all_gather = None
    # Vocab-parallel embedding geometry, set by ``shard_for_tp``. ``None`` means
    # the embedding table still spans the full vocab (single-GPU path), so the
    # forward does a plain lookup with no offset/mask arithmetic.
    _tp_vocab_local = None
    _tp_vocab_lo = None
    # `forward(sample_indices=...)` runs lm_head on those rows only; the model runner reads
    # this flag (see `TndLlamaForCausalLM.takes_sample_indices`).
    takes_sample_indices = True
    # The runner hands host `(query_start_loc, positions)` and the verify mask so
    # speculative verify steps avoid blocking `.tolist()` D2H syncs.
    takes_host_rows = True
    _host_rows = None
    _host_verify_mask = None

    # DeepSeek-V2 / V3 / R1 has NO MTP drafting block (`spec_active=False`,
    # `take_spec_drafts=None`). Keep `handles_spec_verify = False` so the MTP
    # startup guards in `serve.py` and `llm.py` (`--mtp-speculative`) continue to
    # refuse this model instead of instantiating `ModelDraftProposer` on placeholder
    # draft slots.
    handles_spec_verify = False

    @property
    def _verifies_in_one_forward(self) -> bool:
        """True when absorbed MLA paged-prefill verify is safe and exact in one forward.

        Exposed separately from ``handles_spec_verify`` (which gates MTP drafting
        models like DeepSeek-V4) so ``model_runner.py`` can opt dense MLA models
        (DeepSeek-V2 / V2-Lite / V3 / R1) into single-forward speculative verify
        without tripping the ``--mtp-speculative`` MTP guards. False when DSA
        sparse attention is active, because dense absorbed MLA paged prefill
        would ignore DSA top-k selection.
        """
        return not any(
            layer.self_attn.dsa_enabled and layer.self_attn.dsa_top_k > 0
            for layer in self.layers
        )

    def kv_cache_spec(self, block_size: int, *, dtype, kv_dtype=None, num_kv_heads=None,
                      head_dim=None, num_layers=None, **_unused):
        """This model's KV lanes (`tnd.kv_spec.family_default_spec`): one latent per layer (``kv_lora_rank + qk_rope_head_dim``) when the config has ``kv_lora_rank``, else keys and values. The
        runner passes this rank's KV heads and head width (tensor parallelism
        shards the heads)."""
        from tnd.kv_spec import family_default_spec
        return family_default_spec(
            self.config, num_layers=num_layers or self.num_layers,
            num_kv_heads=num_kv_heads or self.num_kv_heads,
            head_dim=head_dim or getattr(self, "head_dim", None)
            or getattr(self.config, "head_dim", self.hidden_size // self.config.num_attention_heads),
            dtype=dtype, kv_dtype=kv_dtype)

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = getattr(config, "num_key_value_heads", 1)

        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = nn.ModuleList([
            DeepseekDecoderLayer(config, i) for i in range(self.num_layers)
        ])
        rms_eps = getattr(config, "rms_norm_eps", 1e-6)
        self.norm = RMSNorm(self.hidden_size, eps=rms_eps)
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)

        # MLA softmax scale (1/sqrt(P+R) × mscale², design §7.1) — uniform across
        # layers. Exposed so model_runner can thread it into the FlashInfer MLA
        # decode plan() (the wrapper bakes sm_scale at plan time; the runner's
        # 1/sqrt(Lkv+R) fallback would otherwise apply the wrong temperature).
        self.sm_scale = self.layers[0].self_attn.sm_scale

    def process_weights_after_loading(self) -> None:
        """Run each MLA layer's ``kv_b_proj`` absorption split after load, and
        stack MoE expert weights for the fused grouped-GEMM path."""
        for layer in self.layers:
            layer.self_attn.process_weights_after_loading()
            mlp = layer.mlp
            if hasattr(mlp, "process_weights_after_loading"):
                mlp.process_weights_after_loading()

    def _load_dsa_indexer(
        self,
        weights: dict[str, torch.Tensor],
        prefix: str = "model.",
    ) -> int:
        """Forward DSA/CSA indexer weight loading to each MLA layer.

        Returns the TOTAL number of indexer tensors loaded across all layers, so
        the loader can hold an architecture that requires the indexer to its
        word. ``model_loader`` calls this once per shard with the raw HF-format
        state dict, whose keys start with
        ``model.layers.N.self_attn.indexer.*``.
        """
        n = 0
        for i, layer in enumerate(self.layers):
            n += layer.self_attn._load_dsa_indexer(
                weights, prefix=f"{prefix}layers.{i}.self_attn.",
            ) or 0
        return n

    def ep_exchange_plan(self, plan, batch: dict):
        """The exchanges of one convoy step for the exchange ledger
        (`tnd._ep_ledger`): one forward per step (the model runner calls the model
        once; the overlap split is off under EP), one exchange per sparse MoE layer
        in layer order, each of T_group rows. None when a layer cannot be drained
        (`DeepseekMoE.ep_exchange_refusal`)."""
        units = [layer.mlp for layer in self.layers
                 if getattr(layer.mlp, "_ep_dispatcher", None) is not None]
        for u in units:
            why = u.ep_exchange_refusal()
            if why is not None:
                _LEDGER.refuse(f"DeepSeek MoE layer: {why}")
                return None
        return units, [(1, int(plan.tokens))]

    def attach_ep_dispatcher(self, dispatcher) -> None:
        """EP Phase 0: attach the process-wide ``EpDispatcher`` to every sparse
        MoE layer (same post-load walk idiom as
        ``process_weights_after_loading``; the runner holds the C++ handle,
        mirroring ``kv_cache._mla_runner``). Dense layers (``DeepseekV2MLP``)
        have no attach hook and are skipped."""
        for layer in self.layers:
            mlp = layer.mlp
            if hasattr(mlp, "attach_ep_dispatcher"):
                mlp.attach_ep_dispatcher(dispatcher)

    def shard_for_tp(self, tp_group) -> None:
        """Shard this model's weights for tensor parallelism.

        Accepts either a real ``torch.classes.tnd_tp.TpGroup`` (has the
        collectives) or a ``tnd.config.TpShard`` geometry object. The loader
        passes the geometry object after model load; the runner later attaches
        the real group via ``attach_tp_group``. The method is idempotent so
        the runner's attach call is safe even after the loader has already
        sharded attention weights.

        For Phase 1, routed MoE experts are replicated on every TP rank (no
        EP-style distribution); the per-expert weights are already sharded by
        the loader's generic ``shard_tensor``, and the all-reduce over the MoE
        layer's combined output completes the partial sum.

        When the TP+EP hybrid is active (``TND_MOE_EP_HYBRID=1``), routed
        experts are index-sharded across the same rank grid by
        ``ep_expert_shard`` and ``ep_combine`` returns the complete sum, so the
        per-expert intermediate shard and the MoE-layer all-reduce are skipped.
        Shared experts stay replicated (full width) for a reduce-free MoE layer.
        """
        world = _tp_group_world(tp_group)
        rank = _tp_group_rank(tp_group)
        if world <= 1:
            return

        moe_ep_hybrid_active = moe_ep_hybrid()
        config = self.config
        # THE GLOBAL COUNT, through the one function that owns the rule. A
        # second call must divide 64, not the 8 the first call wrote back --
        # otherwise re-attaching the real TP group after the loader has already
        # sharded re-shards to 1 head. `global_num_attention_heads` stamps on
        # first read, so whichever of this method and `tp_shard_dims` runs
        # first preserves the value for the other.
        from tnd.config import global_num_attention_heads
        H = global_num_attention_heads(config)
        if H % world != 0:
            raise RuntimeError(
                f"TP shard requires num_attention_heads ({H}) divisible by "
                f"world_size ({world}); got {H % world}."
            )
        local_H = H // world

        # MLA attention head dimensions
        q_head_dim = getattr(
            config, "qk_nope_head_dim", config.hidden_size // H,
        ) + getattr(config, "qk_rope_head_dim", 0)
        v_head_dim = getattr(config, "v_head_dim", config.hidden_size // H)
        P = getattr(config, "qk_nope_head_dim", 0)

        H_kv = getattr(config, "num_key_value_heads", 1)
        local_H_kv = H_kv // world if H_kv % world == 0 else 1

        I = getattr(config, "intermediate_size", config.hidden_size * 4)
        if I % world != 0:
            raise RuntimeError(
                f"TP shard requires intermediate_size ({I}) divisible by "
                f"world_size ({world}); got {I % world}."
            )
        local_I = I // world

        moe_inter = getattr(config, "moe_intermediate_size", I)
        if moe_inter % world != 0:
            raise RuntimeError(
                f"TP shard requires moe_intermediate_size ({moe_inter}) "
                f"divisible by world_size ({world}); got {moe_inter % world}."
            )
        local_moe_inter = moe_inter // world

        # Update model-level geometry so downstream runners (e.g. FlashInfer MLA)
        # size with the rank-local head count.
        #
        # The global count is already stamped: `H` above read it through
        # `global_num_attention_heads`, which stamps on first read. So writing
        # `local_H` back here can no longer destroy it.
        self.num_heads = local_H
        self.num_kv_heads = local_H_kv
        self.config.num_attention_heads = local_H

        for layer in self.layers:
            attn = layer.self_attn
            attn.num_heads = local_H

            # Query projection: column-parallel over the head dimension.
            q_local_out = local_H * q_head_dim
            if attn.q_lora_rank is None:
                _shard_linear_out(attn.q_proj, q_local_out, rank)
            else:
                _shard_linear_out(attn.q_b_proj, q_local_out, rank)
                # q_a_proj stays replicated (small bottleneck).

            # kv_b_proj: column-parallel over the per-head (P+V) dimension.
            kv_b_local_out = local_H * (P + v_head_dim)
            _shard_linear_out(attn.kv_b_proj, kv_b_local_out, rank)

            # o_proj: row-parallel over the per-head V dimension.
            o_local_in = local_H * v_head_dim
            _shard_linear_in(attn.o_proj, o_local_in, rank)

            # Recompute the MLA absorption tensors with the new local head count.
            attn.process_weights_after_loading()

            mlp = layer.mlp
            if isinstance(mlp, DeepseekV2MLP):
                # Dense MLP: column-parallel gate_up, row-parallel down.
                # The loader's generic shard_tensor already slices these; the
                # calls below refresh the module attributes in case the loader
                # left them stale.
                _shard_linear_out(mlp.gate_up_proj, 2 * local_I, rank)
                _shard_linear_in(mlp.down_proj, local_I, rank)
                # forward() splits gate_up by self.intermediate_size, so it must
                # track the local shard width after sharding.
                mlp.intermediate_size = local_I
            elif isinstance(mlp, DeepseekMoE):
                if not moe_ep_hybrid_active:
                    # Shared experts: same sharding pattern as dense MLP.
                    if mlp.shared_experts is not None:
                        # FROM THE CONFIG, NOT FROM THE MODULE.
                        #
                        # `shard_for_tp` runs THREE times on a served model --
                        # `load_model`, `attach_tp_group`, and serve.py's own
                        # call -- and the method promises to be idempotent.
                        # Reading `mlp.shared_experts.intermediate_size` breaks
                        # that promise, because the line below writes the local
                        # width straight back into the attribute this read: at
                        # TP=8 the shared expert went 2048 -> 256 -> 32 -> 4.
                        #
                        # The dense MLP (`local_I`) and the routed experts
                        # (`local_moe_inter`) already derive from `config`, so
                        # they divide the same global every time. Attention got
                        # the same treatment via `global_num_attention_heads`,
                        # for exactly this reason -- see the comment there. The
                        # shared expert was the one width still reading its own
                        # output.
                        #
                        # It surfaced only once the dense FP8-resident path
                        # landed: `_install_blockfp8_linear` REPLACES down_proj
                        # with a `BlockFP8Linear` built from the checkpoint
                        # payload, which later `_shard_linear_in` calls do not
                        # narrow. So `down_proj` held the correct K=256 while
                        # `intermediate_size` kept shrinking, and the two met as
                        #     RuntimeError: blockfp8_linear: x K=4 != weight K=256
                        # Before residency both sides shrank together and stayed
                        # consistent, which is why nothing failed loudly.
                        n_shared = getattr(config, "n_shared_experts", 0) or 0
                        shared_I = moe_inter * n_shared
                        if shared_I % world != 0:
                            raise RuntimeError(
                                f"TP shard requires shared_experts intermediate_size "
                                f"({shared_I} = moe_intermediate_size {moe_inter} x "
                                f"n_shared_experts {n_shared}) divisible by world_size "
                                f"({world}); got {shared_I % world}."
                            )
                        local_shared_I = shared_I // world
                        _shard_linear_out(
                            mlp.shared_experts.gate_up_proj, 2 * local_shared_I, rank,
                        )
                        _shard_linear_in(
                            mlp.shared_experts.down_proj, local_shared_I, rank,
                        )
                        mlp.shared_experts.intermediate_size = local_shared_I

                    # Routed experts (Phase 1 TP): all ranks hold all experts (no EP).
                    # The loader already shards each expert's gate_up/down weights
                    # column/row-wise; no weight redistribution is needed here, but
                    # each expert's split point and reduce flag must match the TP layout.
                    # If the fused path has already freed the per-expert ModuleList,
                    # the stacked w1/w2 already reflect the same sharding; skip.
                    if mlp.experts is not None:
                        for expert in mlp.experts:
                            _shard_linear_out(
                                expert.gate_up_proj, 2 * local_moe_inter, rank,
                            )
                            _shard_linear_in(expert.down_proj, local_moe_inter, rank)
                            expert.intermediate_size = local_moe_inter
                            # The single all-reduce is performed by DeepseekMoE.forward
                            # over the combined routed + shared output; disable the
                            # per-expert reduction to avoid double-summing.
                            expert._tp_reduce_output = False

        # embed_tokens and lm_head are BOTH vocab-parallel over the same row
        # shard: model_loader._TP_VOCAB_SUFFIXES slices both tensors. Compute
        # the local width once and apply it to both ends.
        #
        # embed_tokens was previously left at full width here while the loader
        # still sliced its checkpoint tensor, so weight assignment failed with
        # "Shape mismatch for embed_tokens.weight: expected (V, H), got
        # (V/world, H)" and DeepSeek could never load at TP>1. The fail-closed
        # check in the loader was correct: with a full-width table the sharded
        # rows would otherwise have been dropped.
        vocab = self.vocab_size
        if vocab % world == 0:
            local_vocab = vocab // world
        else:
            # Padded vocab handled by the loader; use the local padded size if
            # a TpShard geometry object is available.
            local_vocab = getattr(tp_group, "vocab_size", None)
            if local_vocab is None:
                local_vocab = getattr(tp_group, "vocab_padded", vocab) // world
        _shard_linear_out(self.lm_head, local_vocab, rank)
        _shard_embedding_rows(self.embed_tokens, local_vocab, rank)
        # Record the geometry the forward lookup needs. Set only after a
        # successful shard so a single-GPU model keeps the plain lookup path.
        self._tp_vocab_local = local_vocab
        self._tp_vocab_lo = rank * local_vocab

        # Store the group handle only when it is a real TpGroup. The loader
        # passes a TpShard (split geometry, no collectives); storing that made
        # `maybe_attach_tp_group` believe a group was already attached, so it
        # skipped the attach and every rank ran without collectives.
        from tnd.config import TpShard
        if not isinstance(tp_group, TpShard):
            self._tp_group = tp_group

    def attach_tp_group(self, group) -> None:
        """Attach this process's ``TpGroup`` so the forward collectives fire.

        Mirrors ``attach_ep_dispatcher`` (``_ep_runner.py``): the runner owns
        the group's lifetime and calls this once after load, before any CUDA
        graph capture. Until it is called — and forever, when TP wiring was
        never requested — every glue point is one ``is None`` check and the
        model is byte-identical to pre-TP.
        """
        from tnd._tp_ops import all_gather, all_reduce_sum

        self._tp_group = group
        self._tp_all_reduce = all_reduce_sum
        self._tp_all_gather = all_gather
        self.shard_for_tp(group)
        for m in self.modules():
            if isinstance(m, (DeepSeekMLA, DeepseekV2MLP, DeepseekMoE)):
                m._tp_group = group
                m._tp_all_reduce = all_reduce_sum
                m._tp_all_gather = all_gather

    @torch.inference_mode()
    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: MLAPagedKVCache,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_decodes: int,
        num_prefills: int,
        max_seq_len: int = 0,
        *,
        return_hidden_states: bool = False,
        skip_lm_head: bool = False,
        spec_verify_mask: torch.Tensor | None = None,
        num_verify: int = 0,
        sample_indices: torch.Tensor | None = None,
    ):
        """Forward pass; see ``TndLlamaForCausalLM.forward`` for the contract.

        When ``spec_verify_mask`` marks verify rows, dense MLA routes them in
        one forward through absorbed paged-prefill (``kv_cache._mla_runner`` on
        CUDA, or the exact absorbed paged-prefill reference on CPU); DSA sparse
        models refuse rather than dropping top-k masking. ``sample_indices``
        narrows ``lm_head`` (and the TP vocab all-gather) to those flat rows,
        as in ``TndLlamaForCausalLM.forward``.
        """
        eff_decodes = int(num_decodes)
        eff_prefills = int(num_prefills)
        spec_verify_paged = False
        host_qsl = None
        planned_prefill_here = False
        mla_runner = getattr(kv_cache, "_mla_runner", None)
        if spec_verify_mask is not None:
            num_reqs = eff_decodes + eff_prefills
            capturing = positions.is_cuda and torch.cuda.is_current_stream_capturing()
            host_verify_mask = None if capturing else self._host_verify_mask
            host_rows = None if capturing else self._host_rows
            if host_verify_mask is not None:
                if len(host_verify_mask) != int(spec_verify_mask.shape[0]):
                    raise ValueError(
                        f"TndDeepseekV2ForCausalLM: host verify mask has "
                        f"{len(host_verify_mask)} rows, forward got "
                        f"{int(spec_verify_mask.shape[0])}"
                    )
                mask = [bool(v) for v in host_verify_mask]
            else:
                if capturing or (
                    spec_verify_mask.is_cuda and torch.cuda.is_current_stream_capturing()
                ):
                    raise RuntimeError(
                        "DeepSeek MLA speculative verify cannot run inside CUDA graph capture "
                        "without host_verify_mask (refusing spec_verify_mask.tolist() sync)"
                    )
                mask = [bool(v) for v in spec_verify_mask.tolist()]
            n_verify_rows = sum(1 for v in mask[:num_reqs] if v)
            eff_verify = int(num_verify) if int(num_verify) > 0 else n_verify_rows
            if int(num_verify) > 0 and n_verify_rows != int(num_verify):
                raise RuntimeError(
                    f"DeepSeek MLA speculative verify row mismatch: spec_verify_mask "
                    f"marks {n_verify_rows} rows in [0:{num_reqs}] but "
                    f"num_verify={num_verify}"
                )
            if eff_verify > 0:
                if not self._verifies_in_one_forward:
                    raise RuntimeError(
                        "DeepSeek DSA sparse attention does not support absorbed MLA "
                        "speculative verify; serve without a draft proposer"
                    )
                if host_rows is not None:
                    qsl_h, pos_h = host_rows[0], host_rows[1]
                    if len(qsl_h) != num_reqs + 1 or len(pos_h) != int(token_ids.shape[0]):
                        raise ValueError(
                            f"TndDeepseekV2ForCausalLM: host rows describe another batch: "
                            f"{len(qsl_h) - 1} rows and {len(pos_h)} tokens, forward got "
                            f"{num_reqs} rows and {int(token_ids.shape[0])} tokens"
                        )
                    qsl = [int(v) for v in qsl_h]
                else:
                    if capturing or (
                        query_start_loc.is_cuda and torch.cuda.is_current_stream_capturing()
                    ):
                        raise RuntimeError(
                            "DeepSeek MLA speculative verify cannot run inside CUDA graph capture "
                            "without host_rows (refusing query_start_loc.tolist() sync)"
                        )
                    qsl = [int(v) for v in query_start_loc.tolist()]
                host_qsl = qsl
                plain_dec = 0
                while (
                    plain_dec < eff_decodes
                    and not mask[plain_dec]
                    and (qsl[plain_dec + 1] - qsl[plain_dec]) == 1
                ):
                    plain_dec += 1
                orig_decodes = eff_decodes
                eff_decodes = plain_dec
                eff_prefills = num_reqs - eff_decodes
                spec_verify_paged = True
                if mla_runner is not None:
                    if not hasattr(mla_runner, "prepare_prefill"):
                        raise RuntimeError(
                            "DeepSeek MLA speculative verify requires "
                            "kv_cache._mla_runner.prepare_prefill"
                        )
                    mla_scale = getattr(self, "sm_scale", None)
                    if eff_decodes > 0 and eff_decodes != orig_decodes:
                        mla_runner.prepare(
                            block_table[:eff_decodes].to(torch.int32),
                            seq_lens[:eff_decodes].to(torch.int32),
                            scale=mla_scale,
                        )
                    need_plan = (
                        eff_prefills > 0
                        and (
                            eff_decodes != orig_decodes
                            or not mla_runner.prefill_plan_valid()
                        )
                    )
                    if need_plan:
                        from tnd.flashinfer_attention import mla_qo_indptr
                        mla_runner.prepare_prefill(
                            block_table[eff_decodes:num_reqs].to(torch.int32),
                            seq_lens[eff_decodes:num_reqs].to(torch.int32),
                            mla_qo_indptr(query_start_loc[eff_decodes:num_reqs + 1]),
                            scale=mla_scale,
                        )
                        planned_prefill_here = True
                elif token_ids.is_cuda:
                    raise RuntimeError(
                        "DeepSeek MLA speculative verify on CUDA requires "
                        "kv_cache._mla_runner with prepare_prefill; refusing "
                        "prefix-blind SDPA fallback"
                    )
                else:
                    # Pure CPU verify with no _mla_runner: run all rows through
                    # the exact absorbed paged-prefill CPU reference.
                    eff_decodes = 0
                    eff_prefills = num_reqs

        if self._tp_vocab_local is not None:
            # Vocab-parallel embedding: this rank owns padded-vocab rows
            # [lo, lo + local). Token ids are GLOBAL, so translate into local
            # row space, clamp ids owned by other ranks to a valid index (the
            # gather must stay in bounds), then zero their rows so exactly one
            # rank contributes each token. The all-reduce below sums the
            # one-hot-across-ranks contributions into the full hidden vector.
            #
            # Indexing a sharded table with unmodified global ids -- the prior
            # behaviour -- reads out of bounds or returns another token's row,
            # so this mask is a correctness requirement, not an optimisation.
            # Two fused elementwise device ops over [num_tokens]: no host sync,
            # so the decode path stays CUDA-graph capturable.
            hidden_states = _vocab_parallel_embed(
                self.embed_tokens,
                token_ids,
                self._tp_vocab_lo,
                self._tp_vocab_local,
            )
        else:
            hidden_states = self.embed_tokens(token_ids)
        if self._tp_all_reduce is not None:
            # TP Phase 0: embed_tokens is vocab-parallel; each rank contributes
            # its shard and the all-reduce produces the full hidden vector.
            hidden_states = self._tp_all_reduce(self._tp_group, hidden_states)
        residual: torch.Tensor | None = None

        layer_kw = (
            {"spec_verify_paged": True, "host_qsl": host_qsl}
            if spec_verify_paged else {}
        )
        try:
            for layer in self.layers:
                hidden_states, residual = layer(
                    hidden_states, residual,
                    positions, kv_cache, slot_mapping,
                    block_table, seq_lens, query_start_loc,
                    eff_decodes, eff_prefills, max_seq_len,
                    **layer_kw,
                )
        finally:
            if planned_prefill_here and mla_runner is not None:
                mla_runner._prefill_plan_valid = False

        hidden_states, _ = self.norm(hidden_states, residual)
        if skip_lm_head:
            return None, hidden_states
        logits = self.lm_head(
            hidden_states if sample_indices is None
            else hidden_states.index_select(0, sample_indices))
        if self._tp_all_gather is not None:
            # TP Phase 0: lm_head is vocab-parallel; gather the vocab shards.
            logits = self._tp_all_gather(self._tp_group, logits)
            if logits.shape[-1] != self.vocab_size:
                logits = logits[:, : self.vocab_size]
        if return_hidden_states:
            return logits, hidden_states
        return logits
