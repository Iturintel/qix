"""DeepSeek-V4 (``DeepseekV4ForCausalLM``) — capability gate.

DeepSeek-V4 is **not** an MLA model with extra options. Its attention is a
different family, and its MoE and residual stream both changed:

- **CSA** compresses every ``m`` tokens into one KV entry, then selects the
  top-``index_topk`` compressed blocks with a *lightning indexer* and attends
  those with MQA. **HCA** compresses every ``m'`` (``m' >> m``) with no
  selection. Which layer does which is ``compress_ratios``, per layer.
- **mHC** (Manifold-Constrained Hyper-Connections) replaces the plain residual
  stream, with ``hc_sinkhorn_iters`` Sinkhorn iterations per layer.
- The output projection is **grouped and low-rank** (``o_groups``,
  ``o_lora_rank``), not a single ``o_proj``.
- The first ``num_hash_layers`` layers route by a **token-id lookup table**
  rather than by score.

None of that exists in TND yet. This module exists so that says so *precisely*,
at load time, instead of the model half-constructing and returning wrong
numbers. The alternative was worse than an unsupported-architecture error: TND
would have accepted the checkpoint, silently applied softmax routing where the
config asked for ``sqrtsoftplus``, ignored ``compress_ratios`` entirely, and
served fluent nonsense.

Field names and semantics below are read from the reference implementation
shipped with the checkpoint (``inference/model.py`` in
``deepseek-ai/DeepSeek-V4-Flash``), not inferred from the config alone.

Tracking: EPIC-29 (this gate), EPIC-30 (per-layer compressed KV pools),
EPIC-31 (CSA/HCA kernels + lightning indexer).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, NamedTuple

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    import torch
    import torch.nn as nn

    from tnd.kernels.v4_attention import DeepseekV4Attention
    from tnd.models.deepseek import DeepseekMoE

class MissingCapability(NamedTuple):
    """One thing a V4 checkpoint needs that TND does not have."""

    config_field: str
    observed: object
    needs: str


def _get(config: "PretrainedConfig", name: str, default=None):
    return getattr(config, name, default)


def deepseek_v4_missing_capabilities(
    config: "PretrainedConfig",
) -> list[MissingCapability]:
    """Everything about this config TND cannot serve, in dependency order.

    Empty list means TND can serve the checkpoint. Each entry names the config
    field that asked for it, what the field says, and what would have to be
    built — so the error doubles as the work list.

    A field is reported only when the config actually asks for the feature: a
    V4 config with ``num_hash_layers: 0`` does not need hash routing, so it is
    not listed.
    """
    missing: list[MissingCapability] = []

    # IMPLEMENTED IN PHASE 2a, so no longer reported (2026-09-02):
    #   swiglu_limit          -- clamped SwiGLU, DeepseekV2MLP.forward. The clamp
    #                            is ASYMMETRIC (gate from above only); verified
    #                            bit-exact against inference/model.py.
    #   o_groups/o_lora_rank  -- GroupedLowRankOutProj, bit-exact for both
    #                            variants (Pro g=16, Flash g=8).
    #   num_hash_layers       -- DeepseekMoE hash path + int32 tid2eid table;
    #                            selection by token-id lookup, weights still
    #                            gathered from the router scores.
    #   sqrtsoftplus/noaux_tc -- were already present before 2a.
    #
    # What remains below is the genuinely unbuilt part: the KV layout, the
    # indexer, the attention kernels, and the residual stream.
    # `compress_ratios` is MANDATORY for V4, so an absent one is a broken config,
    # not an unneeded capability. Reading `if ratios:` as "nothing to support"
    # let a config whose own class had dropped the field pass this gate cleanly
    # and fail three frames later. Recover it, and refuse if it is truly gone.
    ratios = compress_ratios_of(config)
    if not ratios:
        missing.append(MissingCapability(
            "compress_ratios", None,
            "the field is ABSENT. It is mandatory for V4 -- it is what makes a "
            "layer CSA, HCA or uncompressed -- and DeepseekV4Config drops it "
            "from the constructed object, so it must be read back from "
            "config.json. A V4 checkpoint without it cannot be built."))
    if ratios:
        uniq = sorted({int(r) for r in ratios})
        missing.append(MissingCapability(
            "compress_ratios", uniq,
            "greedy parity against the reference. The layout, the compression, "
            "the heterogeneous stack and the loader have all landed "
            "(kv_cache.py:V4PagedKVCache, kernels/v4_compress.py, "
            "models/deepseek_v4_stack.py, models/deepseek_v4_weights.py), and "
            "43/61 layers run end to end. What is NOT done is a layer-wise "
            "comparison against the reference, so the structure is right and "
            "the numbers are unconfirmed. This field is SOFT: DeepseekV4Config "
            "drops compress_ratios when it constructs itself, so the gate would "
            "see it absent on every real checkpoint; v4_field() reads it back "
            "from config.json at build time.",
        ))

    window = _get(config, "sliding_window") or _get(config, "window_size")
    if window:
        missing.append(MissingCapability(
            "sliding_window", window,
            "capacity budgeting and eviction for the recent-token pool. The pool "
            "exists (2c) and its ring addressing exists "
            "(dsa_index.window_slot_idxs -- all three wrap regimes checked "
            "against the reference), but nothing sizes it against the KV budget "
            "or evicts from it — EPIC-30.",
        ))

    topk = _get(config, "index_topk")
    if topk:
        missing.append(MissingCapability(
            "index_topk", topk,
            f"FP4 activation quantisation for the indexer "
            f"({_get(config, 'index_n_heads')} heads x "
            f"{_get(config, 'index_head_dim')} dim, top-{topk}). Scoring, the "
            "per-block causal mask and top-k selection landed in 2e "
            "(dsa_index.py: relu-before-head-sum, learned per-head weights, "
            "t < (s+1)//ratio visibility, -1 sentinel), and the Hadamard rotation "
            "with it (kernels/v4_rotate.py). Missing is fp4_act_quant on q and on "
            "the indexer's own compressed cache, which moves the scores and so "
            "can move the selected set — EPIC-31.",
        ))

    if _get(config, "hc_mult") or _get(config, "hc_sinkhorn_iters"):
        missing.append(MissingCapability(
            "hc_mult / hc_sinkhorn_iters",
            (_get(config, "hc_mult"), _get(config, "hc_sinkhorn_iters")),
            "nothing further for the block itself: the ops landed in 2b "
            "(`kernels/mhc.py`) and the WIRING in 2f "
            "(`models/deepseek_v4_block.py:V4Block` -- the [b, s, hc, d] stream, "
            "hc_pre before the weighted norms, two independent parameter sets, "
            "verified against Block.forward). Reported only because the block has "
            "no V4 MoE attached and no loader fills its parameters, so it cannot "
            "yet run as part of a model.",
        ))

    n_mtp = (_get(config, "num_nextn_predict_layers")
             or _get(config, "n_mtp_layers"))
    if n_mtp and int(n_mtp) > 0:
        missing.append(MissingCapability(
            "num_nextn_predict_layers", n_mtp,
            "multi-token prediction. Not required for correctness — the loader "
            "already skips MTP tensors with a counted log line — but the head "
            "is where most of the published decode speedup on this model "
            "comes from.",
        ))

    return missing


def format_missing(config: "PretrainedConfig",
                   missing: list[MissingCapability]) -> str:
    """Render the gate result as the body of a NotImplementedError."""
    arch = (_get(config, "architectures") or ["DeepseekV4ForCausalLM"])[0]
    lines = [
        f"{arch} is registered but cannot be served: TND is missing "
        f"{len(missing)} capabilit{'y' if len(missing) == 1 else 'ies'} this "
        f"checkpoint requires.",
        "",
        "DeepSeek-V4 is a different attention family from the V2/V3 MLA models "
        "TND serves (CSA + HCA + lightning indexer + mHC), so this is new "
        "work, not a config flag.",
        "",
    ]
    for i, m in enumerate(missing, 1):
        lines.append(f"  {i}. {m.config_field} = {m.observed!r}")
        lines.append(f"     needs: {m.needs}")
    lines += [
        "",
        "Plan: docs/plans/2026-09-01-deepseek-v4-flash-30m-tpm-8xb300.md",
    ]
    return "\n".join(lines)


# What was MEASURED, so the build log states evidence rather than hope. Every
# number is against DeepSeek's own `inference/model.py` (vendored under
# docs/models/reference/deepseek-v4-flash/), run one Block at a time on a 1xB300
# with tilelang kernels, on real V4-Flash weights, 2026-09-09 (1x B300 parity
# runs at 512 and 8,192 tokens, and a 200-question GSM8K run). The decode attention
# moved to FlashInfer's sparse MLA kernel on 2026-10-17 (`v4_fi_sparse_decode`);
# its GSM8K run: 1x B300, 2026-10-17.
VERIFICATION = (
    "512-token prompt + 32 greedy: forced decoding 31/31, decode argmax 32/32, "
    "prompt argmax 97.7% = the reference's own agreement with itself under a "
    "second activation rounding (97.66%); 8,192-token prompt + 32 greedy with "
    "the indexer selecting in decode: forced decoding 31/31, decode argmax "
    "32/32, KL 0.0011; GSM8K first 200: 197/200 = 98.5% (published 94.39%). "
    "2026-10-17, decode attention on FlashInfer's sparse MLA kernel: GSM8K-1319 "
    "1,273/1,319, first 200: 195/200 (sparse_attn_2src, same node: 1,276/1,319, 196/200)"
)

# Approximations that REMAIN. None of them stops the model from matching the
# reference within the reference's own numerical noise (see VERIFICATION); each
# is a place where TND's arithmetic is deliberately not the reference's, named
# so an operator can find it. The name is kept for the callers that import it.
UNVERIFIED_APPROXIMATIONS = (
    ("num_nextn_predict_layers", "MTP tensors are skipped unless TND_V4_MTP=1 "
                                 "(`tnd.serve --mtp-speculative`). Not a "
                                 "correctness issue (the head is a decode-speed "
                                 "lever: it drafts, the main model verifies)."),
    ("fp8 activation rounding", "the reference rounds activations to fp8 "
                                "(block 128, ue8m0) before every fp8/fp4 GEMM "
                                "and on the KV latent (block 64); TND keeps "
                                "bf16 activations. Measured: the attention "
                                "half is exact to bf16 once the reference's "
                                "rounding is switched off, and that rounding "
                                "moves the reference's own argmax on 2.3% of "
                                "positions."),
    ("indexer score precision", "the reference scores the lightning indexer "
                                "in bf16; TND scores in fp32. Measured: top-512 "
                                "sets agree at Jaccard 0.976 (prefill) / 0.954 "
                                "(decode) after an 8,192-token prompt."),
)
REMAINING_APPROXIMATIONS = UNVERIFIED_APPROXIMATIONS

# The opt-in that guarded the UNVERIFIED model until 2026-09-09. Accepted and
# ignored now, so the scripts and docs that set it keep working.
_OPT_IN = "TND_V4_UNVERIFIED"

# Fields the report still lists but which no longer PREVENT construction: the
# machinery exists and real weights load. They stay in the report because each
# carries an approximation or an unbuilt optimisation, and the report is how an
# operator finds that out.
_SOFT_FIELDS = frozenset({
    "compress_ratios", "sliding_window", "index_topk",
    "hc_mult / hc_sinkhorn_iters", "num_nextn_predict_layers",
})


# Fields DeepSeek's own `DeepseekV4Config` drops when it constructs itself.
# Measured against the real checkpoint: of 46 fields in config.json, exactly
# these two are absent from the object while every neighbour survives.
#
#   compress_ratios   decides whether each layer is uncompressed, CSA or HCA --
#                     without it there is no V4 attention structure at all.
#   num_hash_layers   decides which layers route by token-id lookup instead of
#                     by score. Defaulting it to 0 routes the first three layers
#                     the wrong way, and the model still runs.
#
# Both are recovered from the raw file. Found only by running the real server: a
# unit test builds its config from a SimpleNamespace, so the loss happens inside
# a class the tests never invoke.
_DROPPED_BY_CONFIG_CLASS = ("compress_ratios", "num_hash_layers")


def v4_field(config: "PretrainedConfig", name: str, default=None):
    """A config field, read back from config.json when the class dropped it."""
    import json
    import os

    v = _get(config, name)
    if v is not None:
        return v
    path = _get(config, "_name_or_path") or _get(config, "name_or_path")
    if not path:
        return default

    # `_name_or_path` IS USUALLY A REPO ID, NOT A DIRECTORY.
    #
    # `from_pretrained("deepseek-ai/DeepSeek-V4-Flash")` leaves the repo id
    # there, and that is how a server loads a model -- so an `os.path.isdir`
    # test is false exactly on the common path. This cost a full 149 GiB load:
    # the weights staged, the engine started, and the build refused with
    # "compress_ratios ... is read back from the file; that also failed here",
    # which was true and unhelpful.
    #
    # A repo id resolves through the HF cache instead. `try_to_load_from_cache`
    # touches no network, so it works under HF_HUB_OFFLINE=1, which is how
    # benchmark nodes run.
    candidates = []
    if os.path.isdir(path):
        candidates.append(os.path.join(path, "config.json"))
    else:
        try:
            from huggingface_hub import try_to_load_from_cache
            hit = try_to_load_from_cache(path, "config.json")
            if isinstance(hit, str):
                candidates.append(hit)
        except Exception:                     # no hub, or nothing cached
            pass
    for f in candidates:
        if not os.path.isfile(f):
            continue
        try:
            with open(f) as fh:
                raw = json.load(fh)
        except (OSError, ValueError):
            continue
        if name in raw:
            return raw[name]
    return default


def compress_ratios_of(config: "PretrainedConfig"):
    """``compress_ratios``, recovered from config.json if the class dropped it."""
    r = v4_field(config, "compress_ratios")
    return list(r) if r else None


def build_v4_stack(config: "PretrainedConfig", *, max_seq_len: int = 4096,
                   dtype=None, packed_experts: bool = True):
    """Construct the V4 model from a config."""
    import os

    import torch

    from tnd.models.deepseek_v4_stack import V4LayerStack
    g = lambda k, d=None: _get(config, k, d)          # noqa: E731
    rs = g("rope_scaling") or {}
    ratios = compress_ratios_of(config)
    if not ratios:
        raise ValueError(
            "DeepSeek-V4 requires `compress_ratios` and none could be found. "
            "It is in config.json but DeepseekV4Config drops it, so it is read "
            "back from the file; that also failed here. Without per-layer "
            "ratios there is no CSA/HCA structure to build -- refusing rather "
            "than constructing a uniform-attention model that is not V4.")
    # Tensor parallelism: with TND_TP_WORLD_SIZE in the env the stack is built
    # at this rank's local dims (`tnd.config.v4_tp_shard`); world 1 is identity.
    from tnd.config import tp_wiring_requested, v4_tp_shard
    _tp = v4_tp_shard(config) if tp_wiring_requested() else None
    return V4LayerStack(
        tp=_tp,
        compress_ratios=ratios, num_layers=g("num_hidden_layers"),
        dim=g("hidden_size"), n_heads=g("num_attention_heads"),
        head_dim=g("head_dim"), rope_head_dim=g("qk_rope_head_dim"),
        q_lora_rank=g("q_lora_rank"), o_lora_rank=g("o_lora_rank"),
        o_groups=g("o_groups"), window_size=g("sliding_window"),
        max_seq_len=max_seq_len, vocab_size=g("vocab_size"),
        rope_theta=g("rope_theta", 10000.0),
        compress_rope_theta=g("compress_rope_theta", 160000.0),
        original_seq_len=rs.get("original_max_position_embeddings", 65536),
        rope_factor=rs.get("factor", 16.0), beta_fast=rs.get("beta_fast", 32.0),
        beta_slow=rs.get("beta_slow", 1.0),
        index_n_heads=g("index_n_heads"), index_head_dim=g("index_head_dim"),
        index_topk=g("index_topk"),
        n_routed_experts=g("n_routed_experts"),
        n_activated_experts=g("num_experts_per_tok"),
        moe_inter_dim=g("moe_intermediate_size"),
        # THE GROUPED ("stacked") MoE IS THE DEFAULT since 2026-09-09 (v83).
        # TND_V4_STACKED_EXPERTS=0 selects the per-expert loop for an A/B run.
        #
        # Stacked: one `V4StackedExperts` per layer, the six selected experts of
        # every token served from one packed buffer with no host read. Per-
        # expert: a Python loop over the experts each step, which reads
        # `bincount().tolist()` -- a device->host sync per MoE layer, and the
        # reason that path can never be captured in a CUDA graph
        # (`V4ForCausalLM.supports_cuda_graph`); the static-shape CUDA-graph
        # capture path REQUIRES the grouped path for exactly this reason.
        #
        # It is CORRECT -- the earlier degenerate output was the loader zeroing
        # every E8M0 scale grid via a float8->uint8 value conversion, fixed in
        # V4StackedExperts.assign -- and parity-equivalent to the per-expert loop
        # (max rel deviation ~5e-7, verified 2026-09-13).
        #
        # Correct: the earlier degenerate output was the loader zeroing every
        # E8M0 scale grid via a float8->uint8 value conversion, fixed in
        # V4StackedExperts.assign; `benchmarks/v4_expert_check.py` matches the
        # reference's MoE half to 3e-4 with the same expert ids.
        #
        # Measured, full bench_server matrix (CLAUDE.md: a default flips only on
        # the full protocol), 1xB300, V4-Flash, block 128, 64 requests, 32
        # concurrent, gen tok/s, stacked with CUDA graphs vs per-expert (which
        # cannot graph):
        #     steady   (256 blocks, 14% KV)  29 vs 8     (3.6x)
        #     pressure ( 48 blocks, 73% KV)  27 vs 8     (3.4x)
        # and the streaming client at c1/16/32 (v78, v82). v71's contrary
        # verdict (2026-09-08, grouped -26% at c8 under pressure) was measured
        # while the paged path fed prompts token by token (6.4 tok/s, fixed by
        # v73), so every arm was prefill-bound; it is superseded.
        stacked_experts=os.environ.get("TND_V4_STACKED_EXPERTS", "1") == "1",
        # dropped by DeepseekV4Config; recovered from the file
        num_hash_layers=v4_field(config, "num_hash_layers", 0),
        n_shared_experts=g("n_shared_experts", 1),
        score_func=g("scoring_func", "sqrtsoftplus"),
        route_scale=g("routed_scaling_factor", 1.0),
        swiglu_limit=g("swiglu_limit", 0.0), hc_mult=g("hc_mult", 4),
        hc_sinkhorn_iters=g("hc_sinkhorn_iters", 20),
        norm_eps=g("rms_norm_eps", 1e-6), hc_eps=g("hc_eps", 1e-6),
        dtype=dtype or torch.bfloat16, packed_experts=packed_experts,
        # THE MTP BLOCK loads only on request (TND_V4_MTP=1, set by
        # `tnd.serve --mtp-speculative`): 3.3 GiB of experts plus its dense
        # weights that a server not drafting never reads.
        n_mtp_layers=(int(v4_field(config, "num_nextn_predict_layers", 0) or 0)
                      if os.environ.get("TND_V4_MTP", "0") == "1" else 0))


class TndDeepseekV4ForCausalLM:
    """Builds the V4 model -- behind an explicit opt-in.

    The architecture is implemented -- per-layer compressed KV, CSA/HCA
    attention with the lightning indexer in prefill and decode, mHC, hash
    routing, the MXFP4 loader -- and it has been MEASURED against DeepSeek's
    reference implementation on real V4-Flash weights (VERIFICATION, above).

    Until 2026-09-09 construction required TND_V4_UNVERIFIED=1, because a wrong
    V4 emits fluent text rather than raising and nothing had checked the text.
    That check has been run: parity within the reference's own numerical noise
    at 512 and 8,192 tokens, GSM8K-200 at 98.5%. The opt-in is accepted and
    ignored. A capability the config asks for that is genuinely absent still
    raises; the approximations that remain are logged once, by name.
    """

    def __new__(cls, config: "PretrainedConfig", **kw):
        import logging

        missing = deepseek_v4_missing_capabilities(config)
        hard = [m for m in missing if m.config_field not in _SOFT_FIELDS]
        if hard:
            raise NotImplementedError(format_missing(config, hard))
        logging.getLogger(__name__).info(
            "DeepSeek-V4 built. Verified against DeepSeek's reference "
            "(2026-09-09): %s. Remaining approximations: %s.", VERIFICATION,
            "; ".join(f"{n} -- {why}" for n, why in UNVERIFIED_APPROXIMATIONS))
        # Return the ModelRunner ADAPTER, not the bare stack: tnd_serve drives
        # forward(token_ids, positions, kv_cache, slot_mapping, block_table,
        # seq_lens, query_start_loc, num_decodes, num_prefills) and the stack's
        # own forward takes input_ids. `build_v4_stack` remains available for
        # direct use.
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        return V4ForCausalLM(config, **kw)


# ---------------------------------------------------------------------------
# Phase 2f — mHC layer skeleton (W2).
#
# Below is the *wiring* layer: it consumes the ops already landed in
# ``tnd.kernels.mhc`` (hc_pre, hc_post, hc_reduce_head, hc_expand — verified
# against ``inference/model.py`` + ``inference/kernel.py``) and reproduces
# ``Block.forward`` (model.py:688-700) exactly:
#
#     hc_pre → attn_norm → attn_fn → hc_post
#     hc_pre → ffn_norm → ffn_fn  → hc_post
#
# ``attn_fn`` / ``ffn_fn`` are *injected callables* — the stub seam.  In the
# real model they are ``Attention.__call__`` and ``MoE.__call__``; in tests
# they are fixed tensors so the skeleton can be verified GPU-free.  The stream
# shape is ``[..., hc_mult, d]`` throughout, matching the reference.
#
# This is ADDITIVE: the capability gate above is unchanged in SHAPE, but note
# that it no longer refuses outright. With ``TND_V4_UNVERIFIED=1`` it returns
# the ModelRunner adapter, because the forward pass this comment was written
# against has since landed (``deepseek_v4_runner.V4ForCausalLM``). The skeleton
# below stays the GPU-free verification seam for the mHC wiring.
#
# The torch-dependent symbols are imported lazily so that the gate functions
# (``deepseek_v4_missing_capabilities``, ``format_missing``,
# ``TndDeepseekV4ForCausalLM``) remain importable in a torch-free
# environment — the gate test exploits this.  When torch is available the
# decoder layer and ``v4_layer_forward`` are defined normally.
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn
    from tnd.kernels.mhc import hc_pre, hc_post, hc_reduce_head, hc_expand
    from tnd.kernels.v4_attention import DeepseekV4Attention
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


if _TORCH_AVAILABLE:

    class _V4RMSNorm(nn.Module):
        """RMSNorm matching ``inference/model.py:183`` exactly.

        The reference normalises in fp32, applies the learned weight, then
        casts back to the input dtype.  Re-declared here (rather than reusing
        ``llama.RMSNorm``) so the V4 skeleton is self-contained and its
        behaviour cannot drift if the Llama variant gains a fused path that
        changes semantics on CPU/fp32.
        """

        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            dtype = x.dtype
            xf = x.float()
            var = xf.square().mean(-1, keepdim=True)
            xf = xf * torch.rsqrt(var + self.eps)
            return (self.weight * xf).to(dtype)


    def _v4_rmsnorm(
        x: torch.Tensor, weight: torch.Tensor, eps: float,
    ) -> torch.Tensor:
        """Apply RMSNorm with a raw weight tensor (no nn.Module needed).

        Same math as ``_V4RMSNorm.forward``: fp32 normalise → weight → cast
        back.
        """
        dtype = x.dtype
        xf = x.float()
        var = xf.square().mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(var + eps)
        return (weight * xf).to(dtype)


    def v4_layer_forward(
        stream: torch.Tensor,
        start_pos: int,
        input_ids: torch.Tensor | None,
        *,
        hc_attn_fn: torch.Tensor,
        hc_attn_base: torch.Tensor,
        hc_attn_scale: torch.Tensor,
        hc_ffn_fn: torch.Tensor,
        hc_ffn_base: torch.Tensor,
        hc_ffn_scale: torch.Tensor,
        attn_fn: Callable[..., torch.Tensor],
        ffn_fn: Callable[..., torch.Tensor],
        attn_norm_w: torch.Tensor,
        ffn_norm_w: torch.Tensor,
        norm_eps: float,
        hc_mult: int,
        sinkhorn_iters: int,
        hc_eps: float,
    ) -> torch.Tensor:
        """One mHC decoder layer, transcribed from ``model.py:688-700``.

        The sequence is::

            residual = stream
            x, post, comb = hc_pre(stream, hc_attn_fn, hc_attn_scale, hc_attn_base)
            x = attn_norm(x)
            x = attn_fn(x, start_pos)
            x = hc_post(x, residual, post, comb)

            residual = x
            x, post, comb = hc_pre(x, hc_ffn_fn, hc_ffn_scale, hc_ffn_base)
            x = ffn_norm(x)
            x = ffn_fn(x, input_ids)
            x = hc_post(x, residual, post, comb)
            return x

        ``attn_fn`` / ``ffn_fn`` are injected so the skeleton can be tested
        with fixed-tensor stubs.  The stream is ``[..., hc_mult, d]``
        throughout.
        """
        # --- attention half (model.py:689-693) ---
        residual = stream
        x, post, comb = hc_pre(
            stream, hc_attn_fn, hc_attn_scale, hc_attn_base,
            hc_mult, sinkhorn_iters, norm_eps, hc_eps,
        )
        x = _v4_rmsnorm(x, attn_norm_w, norm_eps)
        x = attn_fn(x, start_pos)
        x = hc_post(x, residual, post, comb)

        # --- FFN half (model.py:695-699) ---
        residual = x
        x, post, comb = hc_pre(
            x, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
            hc_mult, sinkhorn_iters, norm_eps, hc_eps,
        )
        x = _v4_rmsnorm(x, ffn_norm_w, norm_eps)
        x = ffn_fn(x, input_ids)
        x = hc_post(x, residual, post, comb)
        return x


    class DeepseekV4DecoderLayer(nn.Module):
        """mHC decoder layer holding the HC projections + RMSNorms.

        Mirrors ``Block.__init__`` (model.py:652-671): fp32 parameters for
        the HC projections (``hc_*_fn``, ``hc_*_base``, ``hc_*_scale``) and
        two ``RMSNorm``\\ s for the attention and FFN halves.

        ``self.attn`` and ``self.mlp`` are placeholders assigned later — they
        may be any module with a ``forward`` / ``__call__`` whose signature
        matches the reference ``Attention(x, start_pos)`` /
        ``MoE(x, input_ids)``.  In the skeleton they are ``None`` until
        wired; ``forward`` calls ``v4_layer_forward`` with ``self.attn`` /
        ``self.mlp`` injected.
        """

        def __init__(
            self,
            dim: int,
            hc_mult: int = 4,
            norm_eps: float = 1e-6,
            sinkhorn_iters: int = 20,
            hc_eps: float = 1e-6,
        ):
            super().__init__()
            self.norm_eps = norm_eps
            self.hc_mult = hc_mult
            self.hc_sinkhorn_iters = sinkhorn_iters
            self.hc_eps = hc_eps

            mix_hc = (2 + hc_mult) * hc_mult
            hc_dim = hc_mult * dim
            # Reference declares these under set_dtype(torch.float32).
            self.hc_attn_fn = nn.Parameter(
                torch.empty(mix_hc, hc_dim, dtype=torch.float32))
            self.hc_ffn_fn = nn.Parameter(
                torch.empty(mix_hc, hc_dim, dtype=torch.float32))
            self.hc_attn_base = nn.Parameter(
                torch.empty(mix_hc, dtype=torch.float32))
            self.hc_ffn_base = nn.Parameter(
                torch.empty(mix_hc, dtype=torch.float32))
            self.hc_attn_scale = nn.Parameter(
                torch.empty(3, dtype=torch.float32))
            self.hc_ffn_scale = nn.Parameter(
                torch.empty(3, dtype=torch.float32))

            self.attn_norm = _V4RMSNorm(dim, norm_eps)
            self.ffn_norm = _V4RMSNorm(dim, norm_eps)

            # Stub seam: assigned later by the model or the test harness.
            # Must be callable as attn(x, start_pos) / mlp(x, input_ids).
            self.attn: nn.Module | None = None
            self.mlp: nn.Module | None = None

        def forward(
            self,
            stream: torch.Tensor,
            start_pos: int,
            input_ids: torch.Tensor | None,
        ) -> torch.Tensor:
            if self.attn is None or self.mlp is None:
                raise RuntimeError(
                    "DeepseekV4DecoderLayer.forward requires self.attn and "
                    "self.mlp to be assigned (the stub seam).  Assign "
                    "modules with a forward/callable signature matching "
                    "attn(x, start_pos) and mlp(x, input_ids) before calling."
                )
            return v4_layer_forward(
                stream,
                start_pos,
                input_ids,
                hc_attn_fn=self.hc_attn_fn,
                hc_attn_base=self.hc_attn_base,
                hc_attn_scale=self.hc_attn_scale,
                hc_ffn_fn=self.hc_ffn_fn,
                hc_ffn_base=self.hc_ffn_base,
                hc_ffn_scale=self.hc_ffn_scale,
                attn_fn=self.attn,
                ffn_fn=self.mlp,
                attn_norm_w=self.attn_norm.weight,
                ffn_norm_w=self.ffn_norm.weight,
                norm_eps=self.norm_eps,
                hc_mult=self.hc_mult,
                sinkhorn_iters=self.hc_sinkhorn_iters,
                hc_eps=self.hc_eps,
            )
    # ---------------------------------------------------------------------------
    # Phase 2g — _V4MoEAdapter (W5b).
    #
    # ``DeepseekMoE.forward(self, x)`` does not accept ``input_ids``, but the
    # V4 layer skeleton calls ``ffn_fn(x, input_ids)`` (model.py:698).  The
    # reference's ``MoE.forward(self, x, input_ids)`` threads ``input_ids``
    # into the Gate for hash routing.  TND's ``DeepseekMoE._route`` already
    # accepts ``input_ids`` — only ``forward`` does not pass it.  Rather than
    # modifying ``deepseek.py`` (out of W5b scope), this adapter threads
    # ``input_ids`` into ``_route`` and delegates the rest to the underlying
    # module's internal dispatch methods.  On CPU (``x.is_cuda == False``) the
    # naive per-expert loop runs; the fused/EP paths are preserved for GPU.
    # ---------------------------------------------------------------------------

    class _V4MoEAdapter(nn.Module):
        """Wraps ``DeepseekMoE`` to accept ``(x, input_ids)`` per the V4
        layer contract.

        The adapter is a thin pass-through: it calls ``moe._route(x,
        input_ids)`` to get ``(topk_w, topk_idx)`` and then delegates to the
        same dispatch logic as ``DeepseekMoE.forward``.  This is the ONLY
        behavioural difference — routing gets ``input_ids`` for hash layers.
        """

        def __init__(self, moe: "DeepseekMoE"):
            super().__init__()
            self.moe = moe
            # Surface key attributes so checkpoint loading and external code
            # can reach through the adapter transparently.
            self.hidden_size = moe.hidden_size
            self.n_routed = moe.n_routed
            self.top_k = moe.top_k
            self.hash_routing = moe.hash_routing

        def forward(self, x: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
            moe = self.moe
            topk_w, topk_idx = moe._route(x, input_ids)
            if moe._use_fused and x.is_cuda:
                moe._ensure_stacked()
                moe._fp8_device_sync(x)
                dispatcher = moe._ep_dispatcher
                if dispatcher is not None:
                    from tnd import _ep_ops
                    from tnd.kernels.fused_moe_triton import fused_experts_slots
                    recv_x, recv_w, recv_local_ids = _ep_ops.ep_dispatch(
                        dispatcher, x,
                        topk_idx.to(torch.int32).contiguous(),
                        topk_w.to(torch.float32).contiguous(),
                    )
                    packet_out = fused_experts_slots(
                        recv_x, moe.w1, moe.w2, recv_w, recv_local_ids,
                        scales=moe._fp8_scales(),
                    )
                    out = _ep_ops.ep_combine(dispatcher, packet_out)
                elif moe.ep_world > 1:
                    raise RuntimeError(
                        f"DeepseekMoE: TND_EP_WORLD_SIZE={moe.ep_world} shards "
                        "the experts but no EpDispatcher is attached. Attach one "
                        "via attach_ep_dispatcher (runner init) or unset "
                        "TND_EP_WORLD_SIZE."
                    )
                else:
                    from tnd.kernels.fused_moe_triton import fused_experts
                    out = fused_experts(
                        x, moe.w1, moe.w2, topk_w,
                        topk_idx.to(torch.int32),
                        scales=moe._fp8_scales(),
                    )
            else:
                out = moe._forward_naive(x, topk_w, topk_idx)
            if moe.shared_experts is not None:
                out = out + moe.shared_experts(x)
            if moe._tp_all_reduce is not None and not moe._ep_hybrid:
                out = moe._tp_all_reduce(moe._tp_group, out)
            return out


    # ---------------------------------------------------------------------------
    # Phase 2g — TndDeepseekV4Model (W5b).
    #
    # Full model class transcribed from ``Transformer`` (model.py:769-809):
    #
    #     embed → hc_expand → N×Block → hc_reduce_head → norm → lm_head
    #
    # Each ``Block`` is a ``DeepseekV4DecoderLayer`` (W2) wired with a real
    # ``DeepseekV4Attention`` (W5a) and ``DeepseekMoE`` (2a, via adapter).
    # The HC head parameters (``hc_head_fn`` / ``hc_head_base`` /
    # ``hc_head_scale``) are fp32, matching model.py:794-799.  The embedding
    # and LM head are separate (``tie_word_embeddings=False``).
    #
    # This is ADDITIVE: the capability gate (``TndDeepseekV4ForCausalLM``,
    # ``deepseek_v4_missing_capabilities``, ``format_missing``) is unchanged.
    # W6 will point the registry at ``TndDeepseekV4Model`` and retire the
    # refusing class.
    # ---------------------------------------------------------------------------

    class TndDeepseekV4Model(nn.Module):
        """Full DeepSeek-V4 model: embed → hc_expand → layers → hc_reduce_head → lm_head.

        Transcribed from ``Transformer`` (model.py:769-809).  The model holds:

        - ``embed_tokens``: ``nn.Embedding(vocab_size, hidden_size)``.
        - ``layers``: ``nn.ModuleList`` of ``DeepseekV4DecoderLayer``, each
          wired with ``DeepseekV4Attention`` (W5a) and ``DeepseekMoE`` (2a,
          via ``_V4MoEAdapter`` to thread ``input_ids`` into routing).
        - ``hc_head_fn`` / ``hc_head_base`` / ``hc_head_scale``: fp32
          parameters for the HC head reduction (model.py:794-799).
        - ``norm``: ``_V4RMSNorm(hidden_size, norm_eps)``.
        - ``lm_head``: ``nn.Linear(hidden_size, vocab_size, bias=False)``.

        ``forward(token_ids, start_pos=0)`` matches the reference
        ``Transformer.forward`` (model.py:802-808): embed, expand to
        ``hc_mult`` copies, run each layer, collapse via ``hc_reduce_head``,
        normalise, project to logits.
        """

        def __init__(self, config: "PretrainedConfig"):
            super().__init__()
            self.config = config
            self.hidden_size = int(getattr(config, "hidden_size", 4096))
            self.vocab_size = int(getattr(config, "vocab_size", 129280))
            self.hc_mult = int(getattr(config, "hc_mult", 4))
            self.norm_eps = float(getattr(config, "norm_eps",
                                          getattr(config, "rms_norm_eps", 1e-6)))
            self.hc_eps = float(getattr(config, "hc_eps", 1e-6))
            self.hc_sinkhorn_iters = int(getattr(config, "hc_sinkhorn_iters", 20))
            self.num_hidden_layers = int(getattr(config, "num_hidden_layers",
                                                  getattr(config, "n_layers", 7)))
            self.max_batch_size = int(getattr(config, "max_batch_size", 4))
            self.max_seq_len = int(getattr(config, "max_seq_len", 4096))

            # compress_ratios: one entry per layer (last is MTP — ignored).
            ratios = list(getattr(config, "compress_ratios", ()))
            self._compress_ratios = ratios

            # --- embedding (tie_word_embeddings=False → separate lm_head) ---
            self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)

            # --- decoder layers ---
            self.layers = nn.ModuleList()
            for i in range(self.num_hidden_layers):
                layer = DeepseekV4DecoderLayer(
                    dim=self.hidden_size,
                    hc_mult=self.hc_mult,
                    norm_eps=self.norm_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    hc_eps=self.hc_eps,
                )
                # Wire real attention (W5a) and MoE (2a) into the stub seam.
                ratio = ratios[i] if i < len(ratios) else 0
                layer.attn = self._build_attention(config, i, ratio)
                layer.mlp = self._build_moe(config, i)
                self.layers.append(layer)

            # --- HC head parameters (model.py:794-799, fp32) ---
            hc_dim = self.hc_mult * self.hidden_size
            self.hc_head_fn = nn.Parameter(
                torch.empty(self.hc_mult, hc_dim, dtype=torch.float32))
            self.hc_head_base = nn.Parameter(
                torch.empty(self.hc_mult, dtype=torch.float32))
            self.hc_head_scale = nn.Parameter(
                torch.empty(1, dtype=torch.float32))

            # --- final norm + LM head ---
            self.norm = _V4RMSNorm(self.hidden_size, self.norm_eps)
            self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)

        # --- sub-module factories ---

        def _build_attention(
            self, config: "PretrainedConfig", layer_idx: int, ratio: int,
        ) -> "DeepseekV4Attention":
            """Construct ``DeepseekV4Attention`` from config attributes."""
            return DeepseekV4Attention(
                dim=self.hidden_size,
                n_heads=int(getattr(config, "n_heads", 64)),
                q_lora_rank=int(getattr(config, "q_lora_rank", 1024)),
                o_lora_rank=int(getattr(config, "o_lora_rank", 1024)),
                head_dim=int(getattr(config, "head_dim", 512)),
                rope_head_dim=int(getattr(config, "rope_head_dim", 64)),
                n_groups=int(getattr(config, "o_groups",
                                      getattr(config, "n_groups", 8))),
                window_size=int(getattr(config, "window_size", 128)),
                compress_ratio=ratio,
                norm_eps=self.norm_eps,
                max_batch_size=self.max_batch_size,
                max_seq_len=self.max_seq_len,
                rope_theta=float(getattr(config, "rope_theta", 10000.0)),
                compress_rope_theta=float(getattr(config, "compress_rope_theta", 40000.0)),
                original_seq_len=int(getattr(config, "original_seq_len", 0)),
                rope_factor=float(getattr(config, "rope_factor", 40.0)),
                beta_fast=int(getattr(config, "beta_fast", 32)),
                beta_slow=int(getattr(config, "beta_slow", 1)),
                index_n_heads=int(getattr(config, "index_n_heads", 64)),
                index_head_dim=int(getattr(config, "index_head_dim", 128)),
                index_topk=int(getattr(config, "index_topk", 512)),
                indexer_q_lora_rank=int(getattr(config, "q_lora_rank", 1024)),
            )

        def _build_moe(
            self, config: "PretrainedConfig", layer_idx: int,
        ) -> _V4MoEAdapter:
            """Construct ``DeepseekMoE`` (2a) wrapped for the V4 layer contract."""
            from tnd.models.deepseek import DeepseekMoE
            moe = DeepseekMoE(config, layer_idx=layer_idx)
            return _V4MoEAdapter(moe)

        # --- forward (model.py:802-808) ---

        @torch.inference_mode()
        def forward(
            self,
            token_ids: torch.Tensor,
            start_pos: int = 0,
        ) -> torch.Tensor:
            """Full V4 forward: embed → hc_expand → layers → hc_reduce_head → logits.

            Matches ``Transformer.forward`` (model.py:802-808).  Returns
            ``logits`` of shape ``[batch, seq, vocab_size]``.
            """
            h = self.embed_tokens(token_ids)                     # [B, S, D]
            h = hc_expand(h, self.hc_mult)                       # [B, S, hc, D]
            for layer in self.layers:
                h = layer(h, start_pos, token_ids)               # [B, S, hc, D]
            h = hc_reduce_head(                                  # [B, S, D]
                h, self.hc_head_fn, self.hc_head_scale,
                self.hc_head_base, self.norm_eps, self.hc_eps,
            )
            h = self.norm(h)                                     # [B, S, D]
            logits = self.lm_head(h)                             # [B, S, vocab]
            return logits
