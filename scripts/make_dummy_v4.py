"""Write a small DeepSeek-V4 checkpoint with random weights that TND serves
through the same code as V4-Flash.

WHAT IT IS FOR. A GPU round on V4-Flash costs 40 to 60 minutes, most of it
loading 149 GB and starting the server. Questions about control flow -- the
scheduler, the serve loop, graph capture at load, the verify and prefill graphs,
the startup memory measurement and its context walk, chunked prompts, the prefix
cache, termination -- do not need the real weights. This directory loads in
seconds through the real loader (`load_v4_weights_for_model`) and, on a GPU,
takes the kernel routes V4-Flash takes, because every dimension below obeys the
rule of the route that reads it.

THREE PRESETS (``--preset``). ``consistent`` (`DEFAULT_PRESET`: what the command line
builds when no preset is named; `dummy_v4_program`; plan §11): a program in the
weights whose next token is an exact function of the context; ``--width full``
(V4-Flash's widths, 4.04 GiB, the default) or ``--width narrow`` (`CONSISTENT_WIDTHS`,
the tests' build, 56 MiB). Its 16 live tokens (the ones it replies with) are " a" to " p",
a space and one letter each; their ids are read from the tokenizer the build ships
(`live_tokens`), and the build is refused unless the seeded replies of `check_reencode`
re-encode to the same ids (when the client keeps the reply's leading space and the next text
starts with whitespace or punctuation). ``tiny`` (``--preset tiny``, described first below): hidden
512, 4 main layers, 16 experts, vocabulary 512, 28.5 MiB; its bytes for seed 0 are
the same as before the presets existed. It was the command line's default until
2026-11-22; `write` called from Python without a preset still builds it.
``flash-width`` (section FLASH-WIDTH): V4-Flash's own per-layer widths and
vocabulary, fewer layers and experts, 8.5 GiB.

``--mtp-accept RATE`` (tiny only, 0.5 to 0.95) writes other VALUES into the tiny
preset's tensors, so that the MTP block's draft is right at about that rate on
every prompt (section ACCEPTANCE BY CONSTRUCTION, `scripts/dummy_v4_mtp.py`).
Without the option nothing below changes and the bytes are the same.

WHAT IT WRITES (``--out DIR``, the tiny preset):

  * ``config.json``: V4-Flash's config with the dimensions below. Same
    architecture, ``model_type``, quantization block (128 x 128, ue8m0), rope
    scaling and hash routing; 4 main layers with the ratios 0, 4, 128, 4 and one
    MTP layer (ratio 0, as in V4-Flash).
  * ``model.safetensors`` + ``model.safetensors.index.json``: the checkpoint's
    own names and storage formats (`deepseek_v4_quant`'s header table):
    routed experts as packed e2m1 (I8) + E8M0 block-32 scales; attention,
    compressor, indexer, shared-expert and MTP projections as F8_E4M3 + E8M0
    128 x 128 scales; norms, gate, embedding and head in bf16; ``hc_*``,
    ``attn_sink``, ``ape``, the gate bias in fp32; ``tid2eid`` in int64. The
    values are quantised from a seeded dense draw, so the loaded model is that
    dense model up to fp8/fp4 rounding.
  * ``tokenizer.json`` + ``tokenizer_config.json``: a byte-level BPE with the
    model's vocabulary (2 specials, 256 bytes, the rest two-letter merges) and a
    plain chat template, so `AutoTokenizer` and the chat endpoint work.
  * ``dummy_v4.json``: the preset, the seed, the resolved config, the knobs below,
    the MTP description and the size table, for the smoke test.

  The tiny preset stores the compressors' ``wkv`` / ``wgate`` as F8_E4M3 + scale.
  V4-Flash stores them in bf16 without a scale: its index has no
  ``compressor.*.scale`` key, and the size table matches its ``total_size`` only
  that way (FLASH-WIDTH). Kept, so the tiny bytes do not change.

THE DIMENSIONS, and the rule that fixes each one:

  hidden_size 512       the CUDA mHC step (`v4_mhc_fused.cuda_eligible`) needs
                        D % 512 == 0; FlashInfer's MoE needs D % 256 == 0
                        (`mxfp8_quantize(alignment=256)`); the tiled expert
                        kernel needs K % 128 == 0. 512 is the smallest D for all.
  head_dim 512,         FlashInfer's sparse decode (`v4_fi_sparse_decode.supported`)
  qk_rope_head_dim 64   and FlashMLA prefill (`v4_flashmla_prefill.HEAD_DIM`) take
                        head dim 512 only; rope 64 as V4-Flash.
  num_attention_heads   16: a head count FlashInfer's decode has cubins for
                        (8..128); FlashMLA pads to 64.
  o_groups 2            8 heads per output group, as V4-Flash (64 / 8).
  q_lora_rank 128,      one 128 x 128 fp8 scale block each way.
  o_lora_rank 128
  index_n_heads 16,     the tcgen05 decode score (`decode_tc_ok`) takes 16..256
  index_head_dim 128    heads in steps of 16 and keys of exactly 128 dims.
  index_topk 128        selection runs past 128 entries = 512 tokens at ratio 4,
                        so a short prompt reaches the selecting paths.
  sliding_window 128    FlashInfer's decode kernel has a fixed 128-token window.
  moe_intermediate 128  a multiple of 128 (tiled kernel K) and 64 (interleave64).
  n_routed_experts 16,  small; meets every routing floor read in TND's code
  experts_per_tok 4     (see LIMITS).
  num_hash_layers 1     layer 0 hash-routed, the others score-routed: both routes.
  vocab_size 512        2 specials + 256 bytes + 254 merges, so the server's
                        tokenizer encodes any text. Only 8 head rows can win
                        (LIVE_TOKENS: EOS and "a".."g"); see ACCEPTANCE.
  max_position 16384    the RoPE tables; the knobs below cap a sequence at 8,192.

THE KNOBS (in ``dummy_v4.json``; `benchmarks/v4_dummy_flow.py` passes them):

  max_num_seqs 8              8 verify rows at most; the decode and verify graph
                              families stay at a handful of buckets.
  max_prefill_tokens 256      a prompt longer than 256 tokens is cut into chunks
                              (``--max-prefill-tokens``, ``--max-num-batched-tokens``),
                              so a 768-token prompt has two later chunks.
  max_model_len 8192          ``--max-blocks-per-seq 64`` at block 128, a lane size of
                              the selecting decode graphs (see the comment at
                              `KNOBS`): the startup walk steps 256 tokens at a time
                              over at most 8,192 positions, 32 chunks.

THE VALUES. Linear weights N(0, 1/fan_in); norms 1; mHC bases 0 and scales 1;
the router x3 (GATE_GAIN), so a token's experts win by a wide score margin and a
rounding difference rarely changes them; the LM head x4 on 8 live rows and
x0.05 elsewhere; the MTP block follows the main model (`mtp_follows`).

MEASURED ON THE CPU (seed 0, a 40-token prompt, 48 greedy tokens; `load` is
1.7-1.9 s, `write` 1.1 s, 28.5 MiB):

  * ACCEPTANCE: 15 of 32 drafts accepted in fp32 (47 %), 14 of 33 in bf16. Both
    the accept and the reject paths run. Without `mtp_follows` a random MTP block
    drafts tokens the main model never emits: 0 of 47 accepted.
  * TOKEN IDENTITY, MTP on vs off. fp32: the same 48 tokens and the same logits
    to the last bit at every position (max |difference| 0.0). bf16: the first
    difference at token 29 of 48. The head gain does not help: it scales the
    margin and the rounding error of the logits alike. With the router at x1 (head x16),
    bf16 logits moved by 6 to 7 at 4 of 48 positions against fp32 in BOTH routes
    (plain decode included), consistent with a token's expert set changing under
    rounding; at x3 no position moved by more than 1. So token identity between
    two routes is an exact check in fp32 and a statistic in bf16.

ACCEPTANCE BY CONSTRUCTION (``--mtp-accept RATE``; `dummy_v4_mtp` has the full
account). The copy trick above accepts 2.5 % to 47 % by prompt. With the option:
  * 57 head rows can win (A-Z, 0-9, 21 punctuation marks), each with a successor.
    The successor's head row holds the token's unit embedding x a gain, so the
    main model emits the successor unless the context outvotes it;
  * every main layer's ``kv_norm`` weight is 8 (and ``wo_b`` x 1/8): the attention
    picks a few entries instead of averaging many, so the context's vote changes
    from position to position. The compressed entries keep norm weight 1, so their
    share of each attention is smaller than in the default build: use the default
    build for compressor content checks;
  * the MTP block reads the next token's embedding (``e_proj`` the identity) and so
    drafts that token's successor. The draft is wrong where the context outvoted
    the successor: acceptance = 1 - that rate;
  * the gain is fitted to the built weights (`dummy_v4_mtp.fit_gain`): the builder
    loads the checkpoint on the CPU, runs one 2,048-token prefill, solves for the
    gain that gives the wanted rate and writes the weights again (`write`).
EOS is not emitted with the option (a zero head row). The text is made of the 57
characters; no merge of the tokenizer holds one, so a reply encodes back to the
ids that were generated.

LIMITS, stated, not solved:

  * Random weights: the text is meaningless.
  * The routing floors were read on 2026-11-19 (see FLASH-WIDTH, EXPERTS); the
    tiny preset's 16 experts / top-4 meets every one found in TND's code.

FLASH-WIDTH (``--preset flash-width [--layers N] [--experts M]``):

  WIDTHS. Every entry of V4-Flash's config.json (``FLASH_CONFIG``; vendored at
  docs/models/reference/deepseek-v4-flash/config.json, the same sha256 as the
  file on huggingface.co on 2026-11-19) except three: ``num_hidden_layers`` N
  (default 11, odd, at least 5), ``n_routed_experts`` M (default 32) and
  ``compress_ratios`` (`flash_ratios`: V4-Flash's order cut to N layers, [0, 0, 4,
  128, 4, 128, 4, 128, 4, 128, 4] and the MTP's 0; an even N would end 4, 4, so
  it is refused). So hidden 4,096, 64 heads x 512 (rope 64),
  q_lora 1,024, o_lora 1,024 in 8 groups, indexer 64 x 128 with top-k 512,
  expert width 2,048, top-6 + 1 shared expert, hc 4, window 128, 3 hash-routed
  layers, vocabulary 129,280, max_position 1,048,576 (the flow passes its own
  context cap). Every route V4-Flash takes reads the same width here, so no
  width can refuse one.

  EXPERTS. M must be >= top-k + 2 and a multiple of 4 (`flash_width`). Floors
  read in TND's code: `v4_decode_fused.gate_select` needs 1 <= top-k <= M;
  `deepseek_v4_mega.mega_unavailable_reason` needs M <= 512 and top-k + 1 <= 32;
  `trtllm_max_rows` (65,535 - M) * 8 / top-k stays positive; the trtllm layout
  needs hidden % 256 and width % 128 (met). FlashInfer's own routing checks
  (trtllm, Renormalize) are not in this repo and were not read: the multiple
  of 4 is an assumption kept for them.

  SIZE (``size_table``, from the storage formats; printed at write). Per main
  layer: 32 experts x 3 x (2,048 x 4,096 / 2 + 2,048 x 4,096 / 32) = 427.8 MB;
  attention 123.7 MB (wq_b 33.6 MB and wo_a, wo_b 33.6 MB each in fp8, the
  compressors in bf16); the rest 30.3 MB (shared expert 25.2 MB, gate 0.26 MB).
  Embedding and head 129,280 x 4,096 bf16, 1.06 GB each; MTP one layer plus
  e_proj and h_proj. Default total 9,115,500,488 B = 8.49 GiB:

      experts 4.383, attention 1.267, dense 0.310, embedding 0.986,
      head 0.987, mtp 0.556 GiB

  The same arithmetic at 43 layers x 256 experts gives 159,609,485,896 B, the
  ``total_size`` of V4-Flash's own index (tests/test_v4_dummy_flash_width.py).
  On a 32 GB card, 31.4 GiB usable on the 5090 minus 8.49 GiB of weights is
  22.9 GiB. That is arithmetic, not a measurement: it leaves out the CUDA
  context, the workspaces and any copy made at load.

  WRITING. One shard per main layer, one for the MTP block, one for the
  embedding, one for the head (`write_streamed`), named in the index as a
  sharded checkpoint, which `load_v4_weights_for_model` reads. Every tensor is
  drawn from its own generator, seeded by sha256(seed, path) (`FlashValues`),
  so the bytes do not depend on the write order. The process holds one shard and
  one dense tensor at a time; the embedding and head are drawn in blocks of
  EMB_BLOCK rows straight into bf16. Peak resident memory was 2.0 GB, measured
  once (plan §9.3): the 1.06 GB head shard plus the copy `save_file` makes of it.

  TOKENIZER (``--tokenizer``). ``real``: V4-Flash's tokenizer.json and
  tokenizer_config.json from ``--tokenizer-dir`` or huggingface.co, checked
  against their sha256 (`REAL_TOKENIZER`). They hold no chat template; TND's
  server then joins the messages, as for V4-Flash. ``bytes``: a byte-level BPE
  with the same ids where they matter (specials 0 to 2, the 256 bytes at 3 to
  258, so "a" is 67), padded to 129,280 ids. The weights do not depend on the
  choice: the live rows are EOS (1) and "a".."g" (67 to 73) in both.

  ACCEPTANCE: THE CYCLE CONSTRUCTION (`FlashValues`). The tiny preset's copy
  trick needs a text that repeats; at hidden 1,024 the random text stopped
  repeating and no draft was accepted (plan G3a). flash-width builds the next
  token instead of hoping for it:
    * every embedding row is G * (z_t + c * u): its own random direction z_t and
      a direction u every row shares (G 2, c 0.5);
    * the head row of each letter of the cycle a -> b -> c -> d -> e -> f -> a
      holds 8 / sqrt(D) * unit(z_prev): the final hidden state, which carries the
      current token's embedding, scores the next letter about 8 * cos higher
      than any other row (a matched filter). The row of "a" also holds
      6 / sqrt(D) * unit(u), so a token outside the cycle (a prompt token) is
      followed by "a". The random part of a live row is x 0.25, of a dead row
      x 0.05. EOS and "g" are live rows outside the cycle: they win only where
      that random part decides, which the cycle never leaves to it;
    * the MTP block reads the next token's embedding (``e_proj`` the identity,
      ``h_proj`` 0.1 x identity, its attention and FFN outputs x 0.1, the main
      model's head reduction), so it predicts the letter after the next one. For
      the letters outside FLASH_GOOD ("b", "d", "e", "f") ``e_proj`` sends the
      letter's direction to the next letter's, so the draft is one letter ahead
      and is rejected.
  The main model walks the cycle; a right draft emits two letters and a wrong
  one emits one, so the walk from "a" is a (accept), c (accept), e (reject),
  f (reject), a: 1 of 2 drafts accepted (`cycle_acceptance`), for every prompt.
  The cost: the next token no longer depends on the context, so a token-identity
  check (MTP on vs off, chunked vs whole, a prefix-cache hit) cannot see a wrong
  attention, FFN or KV-cache output here; the flow prints those as not
  applicable. What is exact instead: the text is the cycle from "a", and the
  accept count is `cycle_walk`'s. EOS is never emitted, so every request ends at
  max_tokens.

  THE FLOW'S LONG PROMPT (``long_prompt_tokens`` in the knobs): index_topk 512 x
  ratio 4 = 2,048 tokens is where the indexer starts to select; the flow runs one
  MTP request on a prompt 512 tokens past that.

  MEASURED ON THE CPU: see the plan's flash-width section (the widths each
  number was measured at, and what was not measured).

    python scripts/make_dummy_v4.py --out /tmp/dummy-v4-c [--seed 0] \\
        [--width full|narrow] [--eos-cells 2] [--experts M] [--tokenizer real|bytes] \\
        [--max-ctx 32768|262144]
    python scripts/make_dummy_v4.py --out /tmp/dummy-v4 --preset tiny [--head-gain 4]
    python scripts/make_dummy_v4.py --out /tmp/dummy-v4-a80 --preset tiny --mtp-accept 0.8
    python scripts/make_dummy_v4.py --out /tmp/dummy-v4-fw --preset flash-width \\
        [--layers 11] [--experts 32] [--tokenizer real|bytes] [--tokenizer-dir DIR]
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import math
import os
import sys
import time
import urllib.request

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "python"))
sys.path.insert(0, os.path.join(_REPO, "scripts"))

import torch  # noqa: E402

import dummy_v4_mtp as MTP  # noqa: E402

# The tiny preset's copy construction and the MTP weights it damps live in `dummy_v4_mtp`.
mtp_follows, _damped = MTP.follows, MTP.damped

VOCAB = 512
CONFIG = {
    "architectures": ["DeepseekV4ForCausalLM"],
    "model_type": "deepseek_v4",
    "attention_bias": False, "attention_dropout": 0.0,
    "bos_token_id": 0, "eos_token_id": 1,
    "expert_dtype": "fp4",
    "hc_eps": 1e-06, "hc_mult": 4, "hc_sinkhorn_iters": 20,
    "head_dim": 512, "hidden_act": "silu", "hidden_size": 512,
    "index_head_dim": 128, "index_n_heads": 16, "index_topk": 128,
    "initializer_range": 0.02, "max_position_embeddings": 16384,
    "moe_intermediate_size": 128, "n_routed_experts": 16, "n_shared_experts": 1,
    "norm_topk_prob": True, "num_attention_heads": 16, "num_experts_per_tok": 4,
    "num_hidden_layers": 4, "num_hash_layers": 1, "num_key_value_heads": 1,
    "num_nextn_predict_layers": 1, "o_groups": 2, "o_lora_rank": 128,
    "q_lora_rank": 128, "qk_rope_head_dim": 64,
    "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3",
                            "quant_method": "fp8", "scale_fmt": "ue8m0",
                            "weight_block_size": [128, 128]},
    "rms_norm_eps": 1e-06,
    "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 16,
                     "original_max_position_embeddings": 65536, "type": "yarn"},
    "rope_theta": 10000, "routed_scaling_factor": 1.5,
    "scoring_func": "sqrtsoftplus", "sliding_window": 128, "swiglu_limit": 10.0,
    "tie_word_embeddings": False, "topk_method": "noaux_tc",
    "torch_dtype": "bfloat16", "transformers_version": "4.57.1",
    "use_cache": True, "vocab_size": VOCAB, "compress_rope_theta": 160000,
    # 4 main layers, then the MTP layer's entry (V4-Flash: [0, 0, 4, 128, ..., 4, 0])
    "compress_ratios": [0, 4, 128, 4, 0],
}
# The LM head rows that can win the argmax: EOS and 7 printable byte tokens
# ("a".."g", ids 2 + byte). Every other row is scaled by DEAD_ROW_GAIN.
LIVE_TOKENS = (1,) + tuple(2 + b for b in range(ord("a"), ord("g") + 1))
DEAD_ROW_GAIN = 0.05
# The router's weights are scaled up so the top-k experts of a token win by a
# wide score margin: a bf16 rounding difference then rarely changes which
# experts a token goes to (a changed expert set moves the logits by ~6 at a
# head gain of 16, measured on the CPU before this).
GATE_GAIN = 3.0
# max_model_len is 8192, a lane size of the selecting decode graphs. With 4096 (32 blocks)
# the graph of lane width 2048 (context 8192) is captured and `_SelectGraphs.measure` prices
# it at position 8191, past the 32-column block table: an out-of-bounds gather and a
# device-side assert at load (found on a B300, 2026-11-12; the engine defect is not fixed).
KNOBS = {"max_num_seqs": 8, "max_prefill_tokens": 256, "max_model_len": 8192,
         "block_size": 128}

FP8_MAX, FP8_BLOCK, FP4_BLOCK = 448.0, 128, 32
# Module-path suffixes the checkpoint stores as F8_E4M3 + E8M0 128 x 128.
FP8_SUFFIXES = (
    "attn.wq_a.weight", "attn.wq_b.weight", "attn.wkv.weight", "attn.wo_a.weight",
    "attn.wo_b.weight", "attn.compressor.wkv.weight", "attn.compressor.wgate.weight",
    "attn.indexer.wq_b.weight", "attn.indexer.compressor.wkv.weight",
    "attn.indexer.compressor.wgate.weight", "ffn.shared_experts.w1.weight",
    "ffn.shared_experts.w2.weight", "ffn.shared_experts.w3.weight",
    "e_proj.weight", "h_proj.weight",
)
# Stored in fp32 (the rest of the dense tensors are bf16, tid2eid int64).
FP32_SUFFIXES = ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn",
                 "hc_ffn_base", "hc_ffn_scale", "hc_head_fn", "hc_head_base",
                 "hc_head_scale", "attn_sink", "ape", "gate.bias")
# flash-width stores the compressors' wkv / wgate in bf16 without a scale, as V4-Flash's reference
# says (docs/models/reference/deepseek-v4-flash/model.py:295, "wkv and wgate in the checkpoint is
# stored in bf16"). Its index has no `compressor.*.scale` key, and `size_table` at 43 layers x 256
# experts equals the index's total_size only with them in bf16.
FLASH_FP8_SUFFIXES = tuple(s for s in FP8_SUFFIXES if "compressor" not in s)


# ---- the presets ------------------------------------------------------------

# V4-Flash's config.json (docs/models/reference/deepseek-v4-flash/config.json, sha256 b628e633...,
# equal to the file on huggingface.co on 2026-11-19). flash-width takes it whole and changes
# `num_hidden_layers`, `n_routed_experts` and `compress_ratios` (`flash_ratios`).
FLASH_CONFIG = dict(CONFIG, **{
    "hidden_size": 4096, "num_attention_heads": 64, "o_groups": 8, "o_lora_rank": 1024,
    "q_lora_rank": 1024, "index_n_heads": 64, "index_topk": 512, "moe_intermediate_size": 2048,
    "n_routed_experts": 256, "num_experts_per_tok": 6, "num_hidden_layers": 43,
    "num_hash_layers": 3, "max_position_embeddings": 1048576, "vocab_size": 129280})
FLASH_LAYERS, FLASH_EXPERTS = 11, 32      # the defaults: 8.49 GiB of weights (see the docstring)
# The flow's long prompt: 512 tokens past index_topk x ratio 4 (2,048), where the indexer selects.
FLASH_KNOBS = dict(KNOBS, prompt_unit="tokens",
                   long_prompt_tokens=FLASH_CONFIG["index_topk"] * 4 + 512)


@dataclasses.dataclass(frozen=True)
class Preset:
    """What `write` builds: config.json, the flow's knobs, the tokenizer (``tiny``, ``real``:
    V4-Flash's files from ``tokenizer_dir`` or huggingface.co, or ``bytes``).
    ``mtp_accept`` (tiny only): the acceptance the MTP block is built for
    (`dummy_v4_mtp`); None is the default copy construction."""
    name: str
    config: dict
    knobs: dict
    tokenizer: str = "tiny"
    tokenizer_dir: str | None = None
    fp8: tuple = FP8_SUFFIXES       # module-path suffixes stored as F8_E4M3 + E8M0 (`stored`)
    mtp_accept: float | None = None
    eos_cells: int = 2              # consistent only: the EOS cells of the program's OUT table
    width: str = "full"             # consistent only: ``full`` or ``narrow`` (`CONSISTENT_WIDTHS`)
    live: tuple | None = None       # consistent only: the live token ids. Leave unset: `write`
                                    # fills them from the tokenizer it ships (`live_tokens`)
                                    # and refuses a preset that names other ids


TINY = Preset("tiny", CONFIG, KNOBS)
PRESET_NAMES = ("tiny", "flash-width", "consistent")
# What the command line builds when no --preset is given (owner's decision, 2026-11-22: the
# consistent build at its full width is the dummy others get). Until then it was tiny; `write`
# called from Python without a preset still builds tiny.
DEFAULT_PRESET = "consistent"


def flash_ratios(layers: int) -> list:
    """V4-Flash's ``compress_ratios`` for ``layers`` main layers plus the MTP entry:
    two 0s, then 4 and 128 in turn, the last main layer 4, then 0. ``flash_ratios(43)``
    is V4-Flash's list. An odd ``layers`` keeps the turn; an even one ends 4, 4."""
    middle = [4 if i % 2 == 0 else 128 for i in range(layers - 3)]
    return [0, 0] + middle + [4, 0]


def flash_width(layers: int = FLASH_LAYERS, experts: int = FLASH_EXPERTS,
                overrides: dict | None = None, tokenizer: str = "real") -> Preset:
    """V4-Flash's widths with ``layers`` main layers and ``experts`` routed experts.
    ``overrides`` replaces config entries (the CPU tests' narrower model). Refuses a layer
    count under 5 or even (the ratios would not alternate) and an expert count under
    ``experts_per_tok + 2`` or not a multiple of 4."""
    cfg = dict(FLASH_CONFIG, **(overrides or {}))
    topk = cfg["num_experts_per_tok"]
    if layers < 5 or layers % 2 == 0:
        raise ValueError(f"--layers {layers}: needs an odd count >= 5 (ratios 0, 0, 4, 128, 4)")
    if experts < topk + 2 or experts % 4:
        raise ValueError(f"--experts {experts}: needs >= {topk + 2} (top-{topk} + 2) and % 4 == 0")
    cfg.update(num_hidden_layers=layers, n_routed_experts=experts,
               compress_ratios=flash_ratios(layers))
    return Preset("flash-width", cfg, FLASH_KNOBS, tokenizer, fp8=FLASH_FP8_SUFFIXES)


CONSISTENT_EXPERTS = 16        # the consistent preset's default: 4.04 GiB (plan §11.2)

# The consistent preset's two widths (``--width``): ``(config entries over V4-Flash's, default
# routed experts, default tokenizer)``. The one definition: the CLI, the tests, the pattern
# configs (`dummy_v4_program.kernel_configs`) and benchmarks/v4_dummy_consistent_check.py read
# it. ``narrow`` is the build the tests pin (digest `b4330030...`,
# tests/test_v4_dummy_consistent.py): the tiny preset's attention widths (the smallest every
# route takes, THE DIMENSIONS above), and two entries the design of 2026-11-22 chose and the
# digest now pins: expert width 640 (5 x 128, a choice, not a floor: at 8 experts the program
# fills K x (K + 1) = 272 neurons of an expert, `Program._moe_plan`) and a vocabulary of 1,024
# ids (the bytes tokenizer: the specials, the 256 bytes, then merges). 8 experts where full
# width takes 16: 4 of the 6 expert groups then hold one expert, which every token selects
# (plan §11.4). The narrow build is for flow and correctness, not kernel timing.
CONSISTENT_WIDTHS = {
    "full": ({}, CONSISTENT_EXPERTS, "real"),
    "narrow": (dict({k: CONFIG[k] for k in ("hidden_size", "num_attention_heads", "o_groups",
                                            "o_lora_rank", "q_lora_rank", "index_n_heads")},
                    moe_intermediate_size=640, vocab_size=1024), 8, "bytes"),
}


def consistent(experts: int | None = None, overrides: dict | None = None,
               tokenizer: str | None = None, eos_cells: int = 2, width: str = "full",
               max_ctx: int | None = None) -> Preset:
    """The ``consistent`` preset: V4-Flash's widths and vocabulary (``width`` ``full``) or the
    narrow ones (`CONSISTENT_WIDTHS`), 5 main layers (ratios 0, 0, 4, 128, 4, the shortest list
    with every attention kind), ``experts`` routed experts (None: the width's default), and the
    program of `dummy_v4_program` as its values. ``overrides`` replaces config entries on top of
    the width's (the CPU checks' vocabulary cut). ``max_ctx``: the context cap (None:
    `dummy_v4_program.MAX_CTX`, 32,768); one of `dummy_v4_program.supported_caps`, else
    refused."""
    import dummy_v4_program as PROG
    if width not in CONSISTENT_WIDTHS:
        raise ValueError(f"--width {width}: takes {', '.join(CONSISTENT_WIDTHS)}")
    base, default_experts, default_tok = CONSISTENT_WIDTHS[width]
    tokenizer = tokenizer or default_tok
    if width == "narrow" and tokenizer != "bytes":
        raise ValueError(f"--width narrow has a vocabulary of {base['vocab_size']:,} ids: it "
                         f"takes --tokenizer bytes (V4-Flash's tokenizer has "
                         f"{FLASH_CONFIG['vocab_size']:,})")
    # The context cap is the length-dependent RoPE patterns' design range, so an engine
    # refuses a longer request (the LLM API derives its per-sequence cap from this entry,
    # `tnd.config._default_max_blocks_per_seq`) instead of emitting text the program does not
    # define. `dummy_v4_program.Program` reads it back from here.
    max_ctx = PROG.MAX_CTX if max_ctx is None else max_ctx
    PROG.check_cap(max_ctx)
    over = dict(base, **(overrides or {}), max_position_embeddings=max_ctx)
    p = flash_width(5, default_experts if experts is None else experts, over, tokenizer)
    if not 0 <= eos_cells <= PROG.Tables.hard_cells():
        raise ValueError(f"--eos-cells {eos_cells}: takes 0 to {PROG.Tables.hard_cells()}")
    return dataclasses.replace(p, name="consistent", eos_cells=eos_cells, width=width)


def resolve(name: str, layers: int | None = None, experts: int | None = None,
            tokenizer: str | None = None, width: str | None = None,
            max_ctx: int | None = None) -> Preset:
    """The preset ``name`` with the CLI's overrides (None: not given; refused on tiny).
    ``width`` and ``max_ctx`` are the consistent preset's."""
    if name == "tiny":
        if (layers, experts, tokenizer) != (None, None, None):
            raise ValueError("--layers, --experts and --tokenizer need --preset flash-width")
        return TINY
    if name == "consistent":
        if layers is not None:
            raise ValueError("--layers: the consistent preset has 5 main layers")
        return consistent(experts, tokenizer=tokenizer, width=width or "full", max_ctx=max_ctx)
    return flash_width(FLASH_LAYERS if layers is None else layers,
                       FLASH_EXPERTS if experts is None else experts, tokenizer=tokenizer or "real")


# ---- the dense draw ---------------------------------------------------------

def reference_stack(cfg: dict):
    """The model as dense fp32 modules, to read every parameter's name and shape:
    per-expert Linear layers, no fp8 storage, the MTP block built."""
    import types
    from unittest import mock
    from tnd.models.deepseek_v4 import build_v4_stack
    # TND_V4_FP8_GEMM=0 and TND_V4_WO_A=bf16: TND_V4_DENSE_FP8=0 alone does not turn the dense
    # fp8 route off. On an sm_100 GPU the default is mx/auto, and `wo_a` takes DeepGEMM
    # wherever it is installed; the stack would then hold `Fp8BlockLinear` .scale buffers
    # that this builder does not write (found on a B300, 2026-11-12).
    env = {"TND_V4_MTP": "1", "TND_V4_STACKED_EXPERTS": "0", "TND_V4_DENSE_FP8": "0",
           "TND_V4_FP8_GEMM": "0", "TND_V4_WO_A": "bf16", "TND_V4_KV_FP8": "0"}
    with mock.patch.dict(os.environ, env):
        return build_v4_stack(types.SimpleNamespace(**cfg), max_seq_len=256,
                              dtype=torch.float32, packed_experts=False)


_ZERO_LEAVES = ("attn_sink", "bias", "hc_attn_base", "hc_ffn_base", "hc_head_base")
_ONE_LEAVES = ("hc_attn_scale", "hc_ffn_scale", "hc_head_scale")


def draw(name: str, shape, g: torch.Generator, head_gain: float) -> torch.Tensor:
    """A seeded value for one parameter. Linear weights ~ N(0, 1/fan_in), so each
    layer keeps activations near unit scale; norms 1; mHC bases 0 and scales 1;
    the router and the LM head scaled (`_linear`)."""
    leaf = name.rsplit(".", 1)[-1]
    if "norm" in name or leaf in _ONE_LEAVES:       # every RMSNorm weight, the mHC scales
        return torch.ones(shape)
    if leaf in _ZERO_LEAVES:
        return torch.zeros(shape)
    if leaf == "tid2eid":                           # distinct experts per token
        # The tiny config's expert count, not the config being built: only the tiny preset
        # comes here (`FlashValues.value` draws its own tid2eid over its own count).
        rows = [torch.randperm(CONFIG["n_routed_experts"], generator=g)[:shape[1]]
                for _ in range(shape[0])]
        return torch.stack(rows).to(torch.int64)
    if leaf == "ape":
        return torch.randn(shape, generator=g) * 0.02
    if name == "embed.weight":
        return torch.randn(shape, generator=g)
    return _linear(name, shape, g, head_gain)


def _linear(name: str, shape, g: torch.Generator, head_gain: float) -> torch.Tensor:
    """N(0, 1/fan_in), the router x GATE_GAIN; the LM head x ``head_gain`` on the
    LIVE_TOKENS rows and x DEAD_ROW_GAIN on the rest, so the argmax of the main
    head and of the MTP head (which shares it) falls among the live rows."""
    fan_in = shape[-1] if len(shape) > 1 else shape[0]
    w = torch.randn(shape, generator=g) / math.sqrt(fan_in)
    if name.endswith("ffn.gate.weight"):
        return w * GATE_GAIN
    if name != "lm_head.weight":
        return w
    gain = torch.full((shape[0], 1), DEAD_ROW_GAIN)
    gain[list(LIVE_TOKENS)] = head_gain
    return w * gain


# ---- the checkpoint's storage formats ---------------------------------------

def quant_fp8_block(w: torch.Tensor):
    """``[N, K]`` -> (F8_E4M3 payload, E8M0 ``[ceil(N/128), ceil(K/128)]``): the
    power-of-two scale ``2^ceil(log2(amax / 448))`` per 128 x 128 block."""
    N, K = w.shape
    bn, bk = -(-N // FP8_BLOCK), -(-K // FP8_BLOCK)
    pad = torch.zeros(bn * FP8_BLOCK, bk * FP8_BLOCK)
    pad[:N, :K] = w.float()
    blocks = pad.view(bn, FP8_BLOCK, bk, FP8_BLOCK)
    # an all-zero block keeps the smallest E8M0 exponent (byte 1), not a wrapped byte
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=FP8_MAX * 2.0 ** -126)
    e = torch.ceil(torch.log2(amax / FP8_MAX))
    s = torch.exp2(e)
    q = (blocks / s[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX)
    q = q.reshape(bn * FP8_BLOCK, bk * FP8_BLOCK)[:N, :K].to(torch.float8_e4m3fn)
    return q, _e8m0(e)


def _e8m0(e: torch.Tensor) -> torch.Tensor:
    b = (e + 127).to(torch.uint8)
    return b.view(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else b


def quant_mxfp4(w: torch.Tensor):
    """``[N, K]`` -> (packed e2m1 ``[N, K/2]`` as I8, E8M0 ``[N, K/32]``)."""
    from tnd.kernels.v4_moe_mx4 import quant_mxfp4 as q4
    packed, scale, _ = q4(w.float())
    return packed.view(torch.int8), _e8m0(scale.to(torch.float32) - 127)


def stored(path: str, t: torch.Tensor, fp8: tuple) -> dict:
    """``{checkpoint suffix: tensor}`` for one module parameter: ``weight`` (+
    ``scale``) in the checkpoint's format for that kind of tensor. ``fp8`` names the
    module-path suffixes stored as F8_E4M3 + E8M0."""
    if ".ffn.experts." in path:
        p, s = quant_mxfp4(t)
        return {"weight": p, "scale": s}
    if path.endswith(fp8):
        p, s = quant_fp8_block(t)
        return {"weight": p, "scale": s}
    leaf = path.rsplit(".", 1)[-1]
    if leaf == "tid2eid":
        return {"": t.to(torch.int64)}
    if path.endswith(FP32_SUFFIXES):
        return {"": t.float()}
    return {"": t.to(torch.bfloat16)}


# ---- module path -> checkpoint key (the inverse of `remap_v4_key`) -----------

def checkpoint_key(path: str) -> str:
    from tnd.models import deepseek_v4_loader as L
    top = {v: k for k, v in L._TOP.items()}
    if path in top:
        return top[path]
    suffix = {v: k for k, v in L._SUFFIX.items()}
    if path.startswith("blocks."):
        _, li, rest = path.split(".", 2)
        return f"layers.{li}.{suffix.get(rest, rest)}"
    if path.startswith("mtp."):
        rest = path[len("mtp."):]
        mtp = {v: k for k, v in L._MTP_SUFFIX.items()}
        return f"mtp.0.{mtp.get(rest, suffix.get(rest, rest))}"
    raise KeyError(path)


def checkpoint(cfg: dict, seed: int, head_gain: float, succ: float | None = None) -> dict:
    """``{checkpoint key: tensor}``, every parameter of the reference stack in its
    stored format. Checked: every key maps back to its module path. ``succ``: the
    matched-filter gain of the predicting construction; None is the default copy
    construction (`dummy_v4_mtp.apply`)."""
    vals = _values(reference_stack(cfg), seed, head_gain)
    MTP.apply(vals, succ)
    out = {}
    for path, t in vals.items():
        out.update(_entries(path, t, TINY.fp8))
    return out


def _values(stack, seed: int, head_gain: float) -> dict:
    """``{module path: dense value}`` for every checkpoint-held entry, in
    state_dict order, drawn from one seeded generator."""
    g = torch.Generator().manual_seed(seed)
    vals = {}
    for path, p in sorted(stack.state_dict().items()):
        if _persistent(stack, path):
            t = draw(path, tuple(p.shape), g, head_gain)
            vals[path] = t if not p.is_floating_point() else t.float()
    return vals


def _entries(path: str, t: torch.Tensor, fp8: tuple) -> dict:
    """The checkpoint entries of one module path: its key, checked to map back,
    and its stored tensors (``.weight`` and ``.scale`` for a quantised one)."""
    from tnd.models.deepseek_v4_loader import remap_v4_key
    key = checkpoint_key(path)
    if remap_v4_key(key, with_mtp=True) != path:
        raise KeyError(f"{path} -> {key} does not map back")
    return {key if not leaf else f"{key[:-len('.weight')]}.{leaf}": v.contiguous()
            for leaf, v in stored(path, t, fp8).items()}


def _persistent(stack, path: str) -> bool:
    """A state_dict entry the checkpoint holds: not a derived table (RoPE) and
    not a joint buffer built from other weights at load."""
    return not any(x in path for x in ("freqs", "_rope_", "_in_proj"))


def param_shapes(cfg: dict) -> dict:
    """``{module path: shape}`` of every checkpoint-held entry, sorted, read from the
    reference stack built on the meta device (no memory: flash-width's would be tens
    of GB in fp32)."""
    with torch.device("meta"):
        stack = reference_stack(cfg)
    return {p: tuple(t.shape) for p, t in sorted(stack.state_dict().items())
            if _persistent(stack, p)}


# ---- flash-width: the values ------------------------------------------------

def _real_id(ch: str) -> int:
    """The id of a printable ASCII byte token in V4-Flash's vocabulary: ids 3 to 258
    are the 256 bytes in GPT-2's byte-to-character order, which starts with "!" .. "~"
    ("a" is 67; `check_live_ids` reads it from tokenizer.json)."""
    return 3 + ord(ch) - ord("!")


# The head rows that can win the argmax (EOS and "a".."g"), the cycle the main model
# follows (a -> b -> ... -> f -> a) and the letters the MTP block drafts right ("a", "c").
FLASH_LIVE = (1,) + tuple(_real_id(c) for c in "abcdefg")
FLASH_CYCLE = tuple(_real_id(c) for c in "abcdef")
FLASH_GOOD = tuple(_real_id(c) for c in "ac")
# The gains of the cycle construction (`FlashValues`); recorded in dummy_v4.json.
FLASH_GAINS = {"embed": 2.0, "common": 0.5, "cycle": 8.0, "default": 6.0, "live_row": 0.25,
               "dead_row": DEAD_ROW_GAIN, "mtp_damp": 0.1, "h_proj": 0.1}
EMB_BLOCK = 8192                # rows of the embedding and head drawn per seeded block
# The MTP block's head reduction is the main model's (the same seeded draw).
_MTP_ALIAS = {f"mtp.{leaf}": leaf for leaf in ("hc_head_fn", "hc_head_base", "hc_head_scale")}


def cycle_acceptance(n: int, good: set) -> float:
    """Accepted drafts per verify row when the main model walks a cycle of ``n``
    letters and the MTP block drafts right on the ``good`` positions: a right draft
    emits two letters (+2), a wrong one emits one (+1). Counted over the walk's
    steady loop from position 0."""
    x, seen, steps = 0, {}, []
    while x not in seen:
        seen[x] = len(steps)
        steps.append(x in good)
        x = (x + 2 if x in good else x + 1) % n
    loop = steps[seen[x]:]
    return sum(loop) / len(loop)


def cycle_walk(n: int, good: set, emit: int) -> tuple[int, int]:
    """``(accepted drafts, verify rows)`` of ``emit`` tokens from cycle position 0, the last row
    cut at the cap as the worker cuts it (`_cut_to_max_new`). 48 tokens: 16 of 31 (§9.5)."""
    x = accepted = rows = 0
    while emit > 0:
        k = min(2 if x in good else 1, emit)
        accepted, rows, emit, x = accepted + k - 1, rows + 1, emit - k, (x + k) % n
    return accepted, rows


class FlashValues:
    """The value of every flash-width parameter, each drawn from its own seeded
    generator (``sha256(seed, path)``), so a tensor does not depend on what was drawn
    before it. Linear weights as the tiny preset (`draw`). Five entries are built:

      * ``embed.weight``: ``G * (z_t + c * u)``, ``z_t`` a N(0, 1) row, ``u`` one N(0, 1)
        vector every row shares (G = gains embed, c = gains common);
      * ``lm_head.weight``: N(0, 1/D) rows x gains live_row on FLASH_LIVE, x dead_row
        elsewhere, plus ``cycle / sqrt(D) * unit(z_prev)`` on each cycle letter's row
        (``prev`` the letter before it) and ``default / sqrt(D) * unit(u)`` on "a";
      * ``mtp.e_proj``: the identity, except that a letter outside FLASH_GOOD is sent
        to the next letter's direction;
      * ``mtp.h_proj``: gains h_proj x the identity;
      * the MTP block's ``attn.wo_b`` and FFN ``w2`` x gains mtp_damp."""

    def __init__(self, cfg: dict, seed: int, gains: dict | None = None):
        self.cfg, self.seed = cfg, seed
        self.gains = dict(FLASH_GAINS, **(gains or {}))
        self.dim, self.vocab = cfg["hidden_size"], cfg["vocab_size"]
        self.u = torch.randn(self.dim, generator=self._gen("common"))
        z = self._embed_rows(FLASH_CYCLE)
        self.zhat = dict(zip(FLASH_CYCLE, z / z.norm(dim=1, keepdim=True)))
        self._special = {"embed.weight": self._embed, "lm_head.weight": self._head,
                         "mtp.e_proj.weight": self._e_proj, "mtp.h_proj.weight": self._h_proj}

    def _gen(self, *key) -> torch.Generator:
        h = hashlib.sha256(repr((self.seed,) + key).encode()).digest()
        return torch.Generator().manual_seed(int.from_bytes(h[:8], "little") >> 1)

    def value(self, path: str, shape: tuple) -> torch.Tensor:
        if path in self._special:
            return self._special[path](shape)
        src = _MTP_ALIAS.get(path, path)
        if src.endswith("tid2eid"):                     # distinct experts per token
            rows = torch.rand(shape[0], self.cfg["n_routed_experts"], generator=self._gen(src))
            return rows.argsort(dim=1)[:, :shape[1]].to(torch.int64)
        t = draw(src, shape, self._gen(src), 0.0)
        return t * self.gains["mtp_damp"] if _damped(path) else t

    def _blocks(self):
        """``(block index, row slice)`` over the vocabulary, EMB_BLOCK rows each."""
        for bi, lo in enumerate(range(0, self.vocab, EMB_BLOCK)):
            yield bi, slice(lo, min(lo + EMB_BLOCK, self.vocab))

    def _z_block(self, bi: int, rows: slice) -> torch.Tensor:
        return torch.randn(rows.stop - rows.start, self.dim, generator=self._gen("embed", bi))

    def _embed_rows(self, ids) -> torch.Tensor:
        rows = dict(self._blocks())
        z = {bi: self._z_block(bi, rows[bi]) for bi in {i // EMB_BLOCK for i in ids}}
        return torch.stack([z[i // EMB_BLOCK][i % EMB_BLOCK] for i in ids])

    def _embed(self, shape) -> torch.Tensor:
        out = torch.empty(shape, dtype=torch.bfloat16)
        g = self.gains
        for bi, rows in self._blocks():
            out[rows] = g["embed"] * (self._z_block(bi, rows) + g["common"] * self.u)
        return out

    def _head(self, shape) -> torch.Tensor:
        out = torch.empty(shape, dtype=torch.bfloat16)
        g, root = self.gains, math.sqrt(self.dim)
        for bi, rows in self._blocks():
            w = torch.randn(rows.stop - rows.start, self.dim, generator=self._gen("head", bi))
            gain = torch.full((w.shape[0], 1), g["dead_row"])
            gain[[i - rows.start for i in FLASH_LIVE if rows.start <= i < rows.stop]] = g["live_row"]
            out[rows] = w / root * gain
        for prev, nxt in zip(FLASH_CYCLE, FLASH_CYCLE[1:] + FLASH_CYCLE[:1]):
            out[nxt] = out[nxt].float() + g["cycle"] / root * self.zhat[prev]
        a = FLASH_CYCLE[0]
        out[a] = out[a].float() + g["default"] / root * self.u / self.u.norm()
        return out

    def _e_proj(self, shape) -> torch.Tensor:
        e = torch.eye(shape[0])
        for cur, nxt in zip(FLASH_CYCLE, FLASH_CYCLE[1:] + FLASH_CYCLE[:1]):
            if cur not in FLASH_GOOD:
                e += torch.outer(self.zhat[nxt] - self.zhat[cur], self.zhat[cur])
        return e

    def _h_proj(self, shape) -> torch.Tensor:
        return self.gains["h_proj"] * torch.eye(shape[0])


# ---- flash-width: the size and the streamed write ----------------------------

PARTS = ("experts", "attention", "dense", "embedding", "head", "mtp")


def part_of(key: str) -> str:
    """The size table's part of a checkpoint key: a main layer's routed experts, its
    attention (compressor and indexer included), the rest of it (shared expert, gate,
    norms, mHC), the embedding, the head (with the final norm and mHC head), the MTP
    block."""
    if key == "embed.weight":
        return "embedding"
    if key.startswith("mtp."):
        return "mtp"
    if not key.startswith("layers."):
        return "head"
    if ".ffn.experts." in key:
        return "experts"
    return "attention" if ".attn." in key else "dense"


def stored_nbytes(path: str, shape: tuple, fp8: tuple) -> int:
    """The bytes `stored` writes for one parameter of ``shape``, from the storage
    format alone: packed e2m1 N*K/2 + E8M0 N*K/32; F8_E4M3 N*K + E8M0 per 128 x 128
    block; int64 8, fp32 4, bf16 2 per element."""
    n = math.prod(shape)
    if ".ffn.experts." in path:
        return n // 2 + n // FP4_BLOCK
    if path.endswith(fp8):
        return n + math.ceil(shape[0] / FP8_BLOCK) * math.ceil(shape[1] / FP8_BLOCK)
    if path.endswith("tid2eid"):
        return 8 * n
    return n * (4 if path.endswith(FP32_SUFFIXES) else 2)


def size_table(preset: Preset) -> dict:
    """``{part: bytes}`` of the checkpoint `write` makes for ``preset``, computed from the
    shapes and storage formats without drawing a value."""
    table = dict.fromkeys(PARTS, 0)
    for path, shape in param_shapes(preset.config).items():
        table[part_of(checkpoint_key(path))] += stored_nbytes(path, shape, preset.fp8)
    return table


def format_size_table(table: dict) -> str:
    total = sum(table.values())
    rows = [f"  {p:<10} {b / 2**30:7.3f} GiB  {b:>14,} B" for p, b in table.items()]
    return "\n".join(rows + [f"  {'total':<10} {total / 2**30:7.3f} GiB  {total:>14,} B"])


def shard_groups(paths) -> list:
    """The module paths of each shard, in write order: the embedding, each main layer,
    the MTP block, then the head with the final norm and the mHC head."""
    def key(p):
        if p == "embed.weight":
            return -1
        if p.startswith("blocks."):
            return int(p.split(".")[1])
        return 10**6 if p.startswith("mtp.") else 10**6 + 1
    return [list(g) for _, g in itertools.groupby(sorted(paths, key=key), key=key)]


def preset_values(preset: Preset, seed: int):
    """The value source of a streamed preset: ``value(path, shape)`` per tensor. A consistent
    preset whose live ids are not set yet takes them from its tokenizer (`live_tokens`)."""
    if preset.name == "consistent":
        import dummy_v4_program as PROG
        live = preset.live or live_tokens(tokenizer_payload(preset)["tokenizer.json"])
        return PROG.ProgramValues(preset.config, seed, eos_cells=preset.eos_cells, live=live)
    return FlashValues(preset.config, seed)


def write_streamed(out: str, preset: Preset, seed: int) -> tuple[dict, int]:
    """Draw, quantise and write one shard at a time (`shard_groups`), so the process
    holds one shard's stored bytes and one dense tensor at a time. Returns
    ``(weight_map, bytes)``."""
    from safetensors.torch import save_file
    shapes, values = param_shapes(preset.config), preset_values(preset, seed)
    groups = shard_groups(shapes)
    weight_map, total = {}, 0
    for i, paths in enumerate(groups, 1):
        name = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        tensors = {}
        for p in paths:
            tensors.update(_entries(p, values.value(p, shapes[p]), preset.fp8))
        save_file(tensors, os.path.join(out, name), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, name))
        total += sum(t.numel() * t.element_size() for t in tensors.values())
    return weight_map, total


# ---- the tokenizer ----------------------------------------------------------

def _bytes_to_unicode() -> dict:
    """GPT-2's byte -> printable character table (byte-level BPE)."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def tokenizer_files(vocab_size: int) -> tuple[dict, dict]:
    """``(tokenizer.json, tokenizer_config.json)``: ids 0 ``<bos>``, 1 ``<eos>``,
    then the 256 bytes, then two-letter merges (a lower-case letter followed by
    a lower-case letter or the space byte) up to ``vocab_size``."""
    b2u = _bytes_to_unicode()
    vocab = {"<bos>": 0, "<eos>": 1}
    for b in range(256):
        vocab[b2u[b]] = len(vocab)
    merges = _letter_merges(vocab, vocab_size)
    tok = _bpe_json(vocab, merges, ("<bos>", "<eos>"))
    template = ("{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
                "{% if add_generation_prompt %}assistant: {% endif %}")
    conf = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<bos>",
            "eos_token": "<eos>", "pad_token": "<eos>", "add_bos_token": False,
            "model_max_length": KNOBS["max_model_len"], "chat_template": template}
    return tok, conf


def _letter_merges(vocab: dict, vocab_size: int) -> list:
    """Adds two-letter tokens (a lower-case letter or the space byte, then a
    lower-case letter) to ``vocab`` up to ``vocab_size``; returns their merges."""
    b2u = _bytes_to_unicode()
    letters = [b2u[c] for c in range(ord("a"), ord("z") + 1)]
    merges = []
    for a, c in itertools.product([b2u[ord(" ")]] + letters, letters):
        if len(vocab) >= vocab_size:
            break
        vocab[a + c] = len(vocab)
        merges.append(f"{a} {c}")
    return merges


def _bpe_json(vocab: dict, merges: list, specials: tuple) -> dict:
    """tokenizer.json of a byte-level BPE whose first ids are ``specials``."""
    special = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                "normalized": False, "special": True} for i, t in enumerate(specials)]
    level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": special,
            "normalizer": None, "pre_tokenizer": level, "post_processor": None,
            "decoder": dict(level),
            "model": {"type": "BPE", "dropout": None, "unk_token": None,
                      "continuing_subword_prefix": None, "end_of_word_suffix": None,
                      "fuse_unk": False, "byte_fallback": False, "vocab": vocab, "merges": merges}}


# V4-Flash's special tokens 0 to 2, and its tokenizer files as fetched from huggingface.co on
# 2026-11-19 (sha256). The files carry no chat template: TND's server joins the messages
# (`csrc/server/chat_template.cpp`, empty template), as it does for V4-Flash.
REAL_SPECIALS = ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>")
REAL_TOKENIZER = {
    "tokenizer.json": "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
    "tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547"}
HF_FLASH = "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/resolve/main/"


def bytes_tokenizer(vocab_size: int) -> tuple[dict, dict]:
    """``(tokenizer.json, tokenizer_config.json)`` of a byte-level BPE with V4-Flash's
    id layout where it matters: the three specials at 0 to 2, the 256 bytes at 3 to 258
    in the same order (so "a" is 67 in both), then two-letter merges, then three- and
    four-letter tokens that no merge reaches, to exactly ``vocab_size`` ids."""
    vocab = {t: i for i, t in enumerate(REAL_SPECIALS)}
    for ch in _bytes_to_unicode().values():
        vocab[ch] = len(vocab)
    merges = _letter_merges(vocab, vocab_size)
    letters = "abcdefghijklmnopqrstuvwxyz"
    fill = ("".join(p) for n in (3, 4) for p in itertools.product(letters, repeat=n))
    for s in fill:
        if len(vocab) >= vocab_size:
            break
        vocab.setdefault(s, len(vocab))
    conf = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": REAL_SPECIALS[0],
            "eos_token": REAL_SPECIALS[1], "pad_token": REAL_SPECIALS[1], "add_bos_token": False,
            "add_eos_token": False, "model_max_length": FLASH_CONFIG["max_position_embeddings"]}
    return _bpe_json(vocab, merges, REAL_SPECIALS), conf


def real_tokenizer(tokenizer_dir: str | None) -> dict:
    """``{file name: bytes}`` of V4-Flash's tokenizer files, from ``tokenizer_dir`` or
    else huggingface.co, each checked against `REAL_TOKENIZER`."""
    out = {}
    for name, sha in REAL_TOKENIZER.items():
        if tokenizer_dir:
            with open(os.path.join(tokenizer_dir, name), "rb") as f:
                data = f.read()
        else:
            data = _fetch(name)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"{name}: sha256 differs from V4-Flash's of 2026-11-19 ({sha[:12]}...)")
        out[name] = data
    return out


def _fetch(name: str) -> bytes:
    """One of V4-Flash's tokenizer files from huggingface.co."""
    req = urllib.request.Request(HF_FLASH + name, headers={"User-Agent": "python-urllib"})
    try:
        return urllib.request.urlopen(req, timeout=120).read()
    except OSError as e:
        raise OSError(f"{HF_FLASH}{name}: {e}. Offline, pass --tokenizer-dir DIR (V4-Flash's "
                      f"tokenizer.json, tokenizer_config.json) or --tokenizer bytes") from e


def check_live_ids(tok: dict) -> None:
    """Raise unless ``tok`` (tokenizer.json) has EOS at 1 and "a".."g" at the ids
    FLASH_LIVE gives them."""
    vocab = tok["model"]["vocab"]
    want = {REAL_SPECIALS[1]: 1, **{c: _real_id(c) for c in "abcdefg"}}
    got = {t: vocab.get(t) for t in want}
    if got != want:
        raise ValueError(f"the tokenizer's live ids {got} differ from {want}")


# ---- the consistent preset's live tokens --------------------------------------
#
# A server returns a reply as text, and a multi-turn client appends that text to its next
# prompt. The live tokens are therefore chosen so that a reply made of them re-encodes to the
# ids the server generated: " a" .. " p", a space and one letter each. A byte-level BPE starts
# a new word at each space, and each of these words is one token in both tokenizers the
# builder ships. Plain letters do not have the property: V4-Flash's tokenizer merges a run of
# letters, so a 64-letter reply came back as about 33 tokens (2026-11-23).
#
# THE PRECONDITION. It holds when the client keeps the reply text as returned (its leading
# space included) and the text it appends after the reply starts with whitespace or
# punctuation. A letter right after the reply can merge with the last live token: with
# V4-Flash's tokenizer, appending "user" leaves 14 of the 16 live tokens intact and turns " b"
# and " m" into " bus" / " mus" + "er" (measured 2026-11-24). A stripped leading space turns
# the first token " a" (260) into "a" (67).
LIVE_TEXTS = tuple(" " + c for c in "abcdefghijklmnopqrstuvwxyz")
# `check_reencode`: the texts a reply is appended to (the joins a client makes; "" is a reply at
# the very start of the text), the text of a second user turn (it starts with "\n", as the
# precondition asks), and the probe's size. Seeded, so every build runs the same sequences.
REENCODE_JOINS = ("", "assistant:\n", "x.", "assistant: ")
REENCODE_TURN = "\nuser: go on\nassistant:\n"
REENCODE_CHECK = {"seed": 0, "random_sequences": 128, "max_len": 300,
                  "fixed_lengths": (1, 2, 64, 300, 1024)}


def _tokenizer_of(tokenizer_json):
    """A `tokenizers.Tokenizer` from the text or bytes of a tokenizer.json."""
    from tokenizers import Tokenizer
    if isinstance(tokenizer_json, bytes):
        tokenizer_json = tokenizer_json.decode("utf-8")
    return Tokenizer.from_str(tokenizer_json)


def live_tokens(tokenizer_json, k: int = 16) -> list:
    """The ids of the first ``k`` texts of `LIVE_TEXTS` (" a" .. " p" for 16) under the
    tokenizer in ``tokenizer_json`` (the text or bytes of a tokenizer.json). Raises
    ValueError, naming the text, when one of them is not exactly one token or does not decode
    back to itself, and when `check_reencode` finds a reply that does not re-encode to its
    own ids. The re-encode property it checks holds only under the precondition above
    `LIVE_TEXTS`: the reply is kept with its leading space, and the text after it starts with
    whitespace or punctuation."""
    if not 1 <= k <= len(LIVE_TEXTS):
        raise ValueError(f"{k} live tokens: takes 1 to {len(LIVE_TEXTS)}")
    tok = _tokenizer_of(tokenizer_json)
    ids = []
    for text in LIVE_TEXTS[:k]:
        enc = tok.encode(text, add_special_tokens=False).ids
        if len(enc) != 1 or tok.decode(enc) != text:
            raise ValueError(f"live token {text!r}: the tokenizer encodes it as {enc} "
                             f"(decoded {tok.decode(enc)!r}); it must be one token that "
                             f"decodes to itself")
        ids += enc
    check_reencode(tok, ids)
    return ids


def check_reencode(tok, ids: list) -> int:
    """Raise ValueError unless each checked reply made of ``ids`` re-encodes to itself under
    ``tok`` (a `tokenizers.Tokenizer`, or a tokenizer.json's text or bytes): for each join of
    `REENCODE_JOINS`, ``encode(join + decode(reply)) == encode(join) + reply``, and the same
    after a second user turn (`REENCODE_TURN`) and a second reply. The replies are
    `REENCODE_CHECK`'s: seeded random sequences of 1 to ``max_len`` ids, plus one of each
    fixed length. Returns the number of replies checked.

    PRECONDITION (not checked here, and false without it): the client keeps the decoded reply
    as is, its leading space included, and the text it appends after the reply starts with
    whitespace or punctuation. A reply followed directly by a letter does not re-encode."""
    import random
    if isinstance(tok, (str, bytes)):           # a str has .encode too: test the type
        tok = _tokenizer_of(tok)
    c = REENCODE_CHECK
    rng = random.Random(c["seed"])
    lengths = list(c["fixed_lengths"]) + [rng.randint(1, c["max_len"])
                                          for _ in range(c["random_sequences"])]

    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    turn = enc(REENCODE_TURN)
    for n in lengths:
        r1, r2 = [rng.choice(ids) for _ in range(n)], [rng.choice(ids) for _ in range(n)]
        t1, t2 = tok.decode(r1), tok.decode(r2)
        for join in REENCODE_JOINS:
            base = enc(join)
            second = join + t1 + REENCODE_TURN
            if (enc(join + t1) != base + r1 or enc(second) != base + r1 + turn
                    or enc(second + t2) != base + r1 + turn + r2):
                raise ValueError(f"a reply of {n} live tokens {ids} does not re-encode to "
                                 f"itself after {join!r}: the next prompt would not hold the "
                                 f"generated ids")
    return len(lengths)


def tokenizer_payload(preset: Preset) -> dict:
    """``{file name: content}`` of the tokenizer files ``preset`` names: the fetched
    files as bytes, a generated one as text (written in text mode, as before)."""
    if preset.tokenizer == "real":
        files = real_tokenizer(preset.tokenizer_dir)
        check_live_ids(json.loads(files["tokenizer.json"]))
        return files
    make = tokenizer_files if preset.tokenizer == "tiny" else bytes_tokenizer
    tok, conf = make(preset.config["vocab_size"])
    if preset.tokenizer == "bytes":
        check_live_ids(tok)
    return {"tokenizer.json": json.dumps(tok, ensure_ascii=False),
            "tokenizer_config.json": json.dumps(conf, indent=2)}


def _write_file(path: str, content) -> None:
    mode, encoding = ("wb", None) if isinstance(content, bytes) else ("w", "utf-8")
    with open(path, mode, encoding=encoding) as f:
        f.write(content)


# ---- load (the server's sequence, without transformers) ----------------------

# The kernel routes of a CPU load. A V4 model chooses its routes from the HOST, not
# from the device it is loaded on: on an sm_100 host the default expert kernel is
# FlashInfer's trtllm MoE, whose weight layout no CPU kernel reads, and the dense
# projections keep their fp8 bytes for a GPU GEMM. A CPU load on that host then
# fails at the first forward ("experts were loaded in the trtllm layout", B300,
# 2026-11-12). These three pins give the routes a host without a GPU takes, so a
# CPU load is the same model on every host. The load is what needs them: the
# expert layout and the fp8 dense weights are fixed there. Removing them from
# `load` fails 1 + 3 of the dummy's tests on a B200. Removing the two extra pins
# (`TND_V4_FP8_GEMM`, `TND_V4_WO_A`) from the tests' forwards, while the forwards
# kept `TND_V4_MOE_KERNEL=gemv`, changed nothing (B200,
# 2026-11-14). The
# forward still reads the expert pin from the environment: see `load`.
CPU_ROUTES = {"TND_V4_MOE_KERNEL": "gemv", "TND_V4_FP8_GEMM": "0", "TND_V4_WO_A": "bf16"}


def route_env(device) -> dict:
    """The environment a model on ``device`` is loaded and run under:
    `CPU_ROUTES` on the CPU, nothing on a GPU (the host's defaults, as served)."""
    return dict(CPU_ROUTES) if torch.device(device).type == "cpu" else {}


def clear_engine_caches() -> int:
    """WORKAROUND FOR AN ENGINE DEFECT; remove it when the engine is fixed.

    `python/tnd/kernels/v4_mhc_fused.py:_F32` is a process-lifetime dict that
    `_f32` (fp32 copies) and `_bf16` (bf16 copies, keys tagged ``"bf16"``) fill
    with converted copies of each layer's ``hc_scale`` / ``hc_base``, keyed by
    ``(data_ptr, dtype, numel)``. Nothing clears it. When an engine or model is
    freed and a later one in the same process gets a tensor at a freed address
    with the same dtype and size (every layer's has), the cache hands it the
    old layer's values. On a B200 (2026-11-14) it held 32 stale entries after
    two released engines. It is the one dict the module keeps for tensor copies; the
    module's other dicts hold timed route choices, not tensors.

    Call this after an engine or model is closed and released, before the next
    is built in the same process. It clears `_F32`, prints how many entries it
    dropped when there were any (so a run's output shows the defect is live),
    and returns that count. Remove it when `_F32` is keyed by something that
    cannot be reused, or is cleared when an engine closes. Whether clearing it
    changes the hidden-1,024 disagreement between two identical engines is
    unmeasured."""
    from tnd.kernels import v4_mhc_fused
    n = len(v4_mhc_fused._F32)
    if n:
        print(f"  cleared {n} stale entries of v4_mhc_fused._F32 (engine defect workaround)",
              flush=True)
    v4_mhc_fused._F32.clear()
    return n


def release_gpu() -> int:
    """After an engine is closed and its last reference dropped: collect it,
    clear the engine caches (`clear_engine_caches`), and hand the allocator's
    cached blocks to the driver, where the next engine's KV sizing
    (`torch.cuda.mem_get_info`) sees them. Returns the entries cleared."""
    import gc
    gc.collect()
    n = clear_engine_caches()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n


def load(path: str, *, mtp: bool, dtype=torch.float32, device="cpu"):
    """The dummy as `tnd.model_loader.load_model` builds a V4 model: the model
    class on the meta device, `to_empty`, the derived tables rebuilt, then
    `load_v4_weights_for_model`. ``config.json`` is read into a namespace, so
    this runs where `transformers` is absent. ``mtp`` sets ``TND_V4_MTP``.

    The routes are pinned to `route_env(device)` only WHILE LOADING; the pins
    are restored on return. A forward of a CPU-loaded model on an sm_100 host
    must hold `route_env(device)` itself (``mock.patch.dict(os.environ,
    route_env("cpu"))``), as the dummy's tests and `scripts/dummy_v4_probe.py`
    do: the expert stack reads `TND_V4_MOE_KERNEL` again at every forward
    (`deepseek_v4_stacked_experts.moe_kernel_name`, default trtllm there). What
    a forward without the pins does on that host was not tested: every
    mutation so far kept `TND_V4_MOE_KERNEL=gemv` at the forward.
    Returns ``(model, report, seconds)``."""
    import types
    from unittest import mock
    from tnd.models.deepseek_v4 import TndDeepseekV4ForCausalLM
    from tnd.models.deepseek_v4_weights import load_v4_weights_for_model
    t0 = time.perf_counter()
    with open(os.path.join(path, "config.json")) as f:
        cfg = types.SimpleNamespace(**json.load(f))
    cfg._name_or_path = path
    with mock.patch.dict(os.environ, {"TND_V4_MTP": "1" if mtp else "0", **route_env(device)}):
        with torch.device("meta"):
            model = TndDeepseekV4ForCausalLM(
                cfg, dtype=dtype, max_seq_len=knobs_of(path)["max_model_len"])
        model.to_empty(device=device)
        model.stack.rebuild_derived_buffers()
        rep = load_v4_weights_for_model(model, path, dtype, device=device)
    return model, rep, time.perf_counter() - t0


# ---- write ------------------------------------------------------------------

def knobs_of(path: str) -> dict:
    """The knobs a directory was written with (its dummy_v4.json), else `KNOBS`."""
    meta = os.path.join(path, "dummy_v4.json")
    if not os.path.exists(meta):
        return KNOBS
    with open(meta) as f:
        return json.load(f)["knobs"]


def _write_tiny(out: str, seed: int, head_gain: float,
                succ: float | None = None) -> tuple[dict, int]:
    """The tiny preset's one shard, drawn in memory from one generator (``succ``:
    see `checkpoint`)."""
    from safetensors.torch import save_file
    tensors = checkpoint(CONFIG, seed, head_gain, succ)
    shard = "model.safetensors"
    save_file(tensors, os.path.join(out, shard), metadata={"format": "pt"})
    size = sum(t.numel() * t.element_size() for t in tensors.values())
    return dict.fromkeys(tensors, shard), size


def _mtp_meta(preset: Preset, head_gain: float, succ: float | None = None,
              seed: int = 0) -> dict:
    """How the MTP block's drafts relate to the main model, for the flow's report."""
    if succ is not None:
        return MTP.describe(preset.mtp_accept, succ)
    if preset.name == "consistent":
        return preset_values(preset, seed).describe(preset.fp8)
    if preset.name == "tiny":
        return {"mode": "follows", "head_gain": head_gain, "live_tokens": list(LIVE_TOKENS)}
    good = {FLASH_CYCLE.index(t) for t in FLASH_GOOD}
    return {"mode": "cycle", "gains": FLASH_GAINS, "live_tokens": list(FLASH_LIVE),
            "cycle": list(FLASH_CYCLE), "good": list(FLASH_GOOD),
            "expected_acceptance": cycle_acceptance(len(FLASH_CYCLE), good)}


def _flash_reference() -> dict:
    """V4-Flash's config as a build is compared with it: `FLASH_CONFIG` with V4-Flash's own
    ratio list (`flash_ratios` at its depth; `FLASH_CONFIG` keeps the tiny list)."""
    return dict(FLASH_CONFIG, compress_ratios=flash_ratios(FLASH_CONFIG["num_hidden_layers"]))


def width_meta(preset: Preset) -> dict:
    """For a consistent build's dummy_v4.json: the width's name (``full`` or ``narrow``) and
    every config entry that differs from V4-Flash's own."""
    ref = _flash_reference()
    return {"name": preset.width,
            "differs_from_v4_flash": {k: {"v4_flash": ref.get(k), "build": v}
                                      for k, v in preset.config.items() if ref.get(k) != v}}


_WIDTH_NOTED = set()


def width_of(path: str) -> str:
    """The width a consistent build in ``path`` was written at: ``width.name`` of its
    dummy_v4.json. A build made before ``--width`` existed has no such entry; its width is then
    read from config.json (``narrow`` when every entry of `CONSISTENT_WIDTHS` ``narrow`` holds,
    ``full`` when none of them differs from V4-Flash's, else ``custom``), with a note on stderr
    once per directory."""
    with open(os.path.join(path, "dummy_v4.json")) as f:
        meta = json.load(f)
    if "width" in meta:
        return meta["width"]["name"]
    cfg = meta["config"]
    narrow = CONSISTENT_WIDTHS["narrow"][0]
    ref = _flash_reference()
    if all(cfg.get(k) == v for k, v in narrow.items()):
        name = "narrow"
    elif all(cfg.get(k) == ref[k] for k in narrow):
        name = "full"
    else:
        name = "custom"
    if path not in _WIDTH_NOTED:
        _WIDTH_NOTED.add(path)
        print(f"note: {path}/dummy_v4.json has no width entry (a build from before --width): "
              f"read from its config as {name}", file=sys.stderr)
    return name


def write(out: str, seed: int = 0, head_gain: float = 4.0, preset: Preset | None = None) -> dict:
    """Write the directory for ``preset`` (default the tiny one); returns what was
    written (preset, dimensions, knobs, sizes, seconds). ``head_gain`` is the tiny
    preset's copy construction's.

    With ``preset.mtp_accept`` the weights are written twice. The first write uses
    `dummy_v4_mtp.START_GAIN`. Then the directory is loaded on the CPU without its
    MTP block, `dummy_v4_mtp.fit_gain` runs one prefill forward and returns the gain
    for the wanted rate, and the second write uses it. Both writes have the same
    tensors and sizes, so the index stays as first written. An earlier build's
    dummy_v4.json in ``out`` is removed first (`dummy_v4_mtp.begin` says why).

    The tokenizer and, for the consistent preset, its live ids are resolved before anything
    in ``out`` is created or removed, so a refused download or a refused live set leaves
    ``out`` as it was. A consistent preset whose ``live`` is set must name the tokenizer's
    own ids (`live_tokens`); other ids are refused."""
    preset = preset or TINY
    t0 = time.perf_counter()
    tok = tokenizer_payload(preset)
    if preset.name == "consistent":
        ids = tuple(live_tokens(tok["tokenizer.json"]))
        if preset.live is not None and tuple(preset.live) != ids:
            raise ValueError(f"the preset's live ids {list(preset.live)} differ from the ids of "
                             f"{list(LIVE_TEXTS[:len(ids)])} in the tokenizer it ships "
                             f"({list(ids)}); leave Preset.live unset")
        preset = dataclasses.replace(preset, live=ids)
    succ = MTP.begin(out, preset.name, preset.mtp_accept)
    os.makedirs(out, exist_ok=True)
    if preset.name == "tiny":
        weight_map, size = _write_tiny(out, seed, head_gain, succ)
    else:
        weight_map, size = write_streamed(out, preset, seed)
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": size},
                   "weight_map": dict(sorted(weight_map.items()))}, f, indent=1)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(preset.config, f, indent=2)
    for name, content in tok.items():
        _write_file(os.path.join(out, name), content)
    if succ is not None:
        succ = MTP.fit_gain(load(out, mtp=False)[0], route_env("cpu"), preset.mtp_accept, seed)
        _write_tiny(out, seed, head_gain, succ)
    meta = {"preset": preset.name, "seed": seed, "config": preset.config, "knobs": preset.knobs,
            "tokenizer": preset.tokenizer, "mtp": _mtp_meta(preset, head_gain, succ, seed),
            "size": size_table(preset), "tensors": len(weight_map), "bytes": size,
            "seconds": round(time.perf_counter() - t0, 2)}
    if preset.name == "consistent":
        meta["width"] = width_meta(preset)
        meta["live"] = {"texts": list(LIVE_TEXTS[:len(preset.live)]), "ids": list(preset.live),
                        "reencode_check": dict(REENCODE_CHECK, joins=list(REENCODE_JOINS),
                                               turn=REENCODE_TURN)}
    with open(os.path.join(out, "dummy_v4.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def _count(lo: int, hi: int):
    """An argparse type: an integer from ``lo`` to ``hi``."""
    def parse(text: str) -> int:
        try:
            n = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if not lo <= n <= hi:
            raise argparse.ArgumentTypeError(f"{n}: takes {lo} to {hi}")
        return n
    return parse


def _ignored_options(a) -> str | None:
    """The message for a CLI option the chosen preset would ignore, else None."""
    given = (a.layers, a.experts, a.tokenizer, a.tokenizer_dir) != (None,) * 4
    rules = ((a.preset == "tiny" and given,
              "--layers, --experts, --tokenizer and --tokenizer-dir need --preset flash-width"),
             (a.preset == "consistent" and a.layers is not None,
              "--layers: the consistent preset has 5 main layers"),
             (a.preset != "consistent" and getattr(a, "eos_cells", None) is not None,
              "--eos-cells applies to --preset consistent only"),
             (a.preset != "consistent" and getattr(a, "width", None) is not None,
              "--width applies to --preset consistent only"),
             (a.preset != "consistent" and getattr(a, "max_ctx", None) is not None,
              "--max-ctx applies to --preset consistent only"),
             (getattr(a, "width", None) == "narrow" and a.tokenizer_dir,
              "--tokenizer-dir reads V4-Flash's files: --width narrow takes --tokenizer bytes"),
             (a.preset != "tiny" and a.head_gain is not None,
              "--head-gain applies to the tiny preset only: add --preset tiny"),
             (a.mtp_accept is not None and (a.preset != "tiny" or a.head_gain is not None),
              "--mtp-accept applies to the tiny preset, without --head-gain: add --preset tiny"),
             (a.tokenizer_dir and a.tokenizer == "bytes",
              "--tokenizer-dir reads V4-Flash's files: use it with --tokenizer real, not bytes"))
    return next((msg for bad, msg in rules if bad), None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--head-gain", type=float, help="tiny only (default 4)")
    ap.add_argument("--mtp-accept", type=MTP.rate, help="tiny only: the rate of right drafts")
    ap.add_argument("--preset", choices=PRESET_NAMES, default=DEFAULT_PRESET,
                    help=f"which dummy to build (default {DEFAULT_PRESET}); the tiny-only "
                         f"options --head-gain and --mtp-accept need --preset tiny")
    import dummy_v4_program as PROG
    hard = PROG.Tables.hard_cells()
    ap.add_argument("--eos-cells", type=_count(0, hard),
                    help=f"consistent only: how many of the output table's "
                         f"{PROG.Tables.cells()} cells emit EOS, 0 to {hard} (the cells "
                         f"that are not easy); default 2")
    ap.add_argument("--width", choices=tuple(CONSISTENT_WIDTHS),
                    help=f"consistent only: full (V4-Flash's widths and vocabulary, the default) "
                         f"or narrow ({_narrow_text()}, the bytes tokenizer: 56 MiB, built in "
                         f"seconds, runs on a CPU; for flow and correctness, not kernel timing)")
    ap.add_argument("--max-ctx", type=int,
                    help=f"consistent only: the context cap, written to config.json as "
                         f"max_position_embeddings; one of {PROG.supported_caps()} (the caps "
                         f"whose RoPE patterns are checked in), default {PROG.MAX_CTX}")
    ap.add_argument("--layers", type=int, help=f"flash-width main layers (default {FLASH_LAYERS})")
    ap.add_argument("--experts", type=int, help=f"flash-width experts (default {FLASH_EXPERTS})")
    ap.add_argument("--tokenizer", choices=("real", "bytes"),
                    help="flash-width: V4-Flash's files (default), or a byte-level BPE with its ids")
    ap.add_argument("--tokenizer-dir", help="flash-width --tokenizer real: read V4-Flash's files "
                                            "from here")
    a = ap.parse_args(argv)
    if refused := _ignored_options(a):
        ap.error(refused)
    try:                        # a refused preset value (--experts, --layers) is a usage error
        preset = dataclasses.replace(resolve(a.preset, a.layers, a.experts, a.tokenizer,
                                             a.width, a.max_ctx),
                                     tokenizer_dir=a.tokenizer_dir, mtp_accept=a.mtp_accept)
    except ValueError as e:
        ap.error(str(e))
    if a.eos_cells is not None:
        preset = dataclasses.replace(preset, eos_cells=a.eos_cells)
    meta = write(a.out, a.seed, 4.0 if a.head_gain is None else a.head_gain, preset)
    name = preset.name + (f", {preset.width}, context cap "
                          f"{preset.config['max_position_embeddings']:,}"
                          if preset.name == "consistent" else "")
    print(f"dummy V4 ({name}) written to {a.out}: {meta['tensors']} tensors, "
          f"{meta['bytes'] / 2**20:.1f} MiB, {meta['seconds']} s, seed {a.seed}")
    print(format_size_table(meta["size"]))
    return 0


def _narrow_text() -> str:
    """The narrow width's entries, for the help text (`CONSISTENT_WIDTHS`)."""
    over, experts, _ = CONSISTENT_WIDTHS["narrow"]
    return (f"hidden {over['hidden_size']}, {over['num_attention_heads']} heads, expert width "
            f"{over['moe_intermediate_size']}, vocabulary {over['vocab_size']:,}, {experts} experts")


if __name__ == "__main__":
    sys.exit(main())
