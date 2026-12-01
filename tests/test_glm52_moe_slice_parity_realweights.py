"""GLM-5.2 real-weights slice parity — dual-use pytest module + CLI.

Validation tooling for the GLM-5.2 bring-up (real-weights
validation), packaged as a
test artifact so it lives under the ``tests/*moe*`` ownership glob. Two ways
to use it:

**As a CLI** (does the downloading + comparison; the mode to run on the GPU
box)::

    python tests/test_glm52_moe_slice_parity_realweights.py --layers 4 --device cuda
    python tests/test_glm52_moe_slice_parity_realweights.py --dry-run            # shard list only
    python tests/test_glm52_moe_slice_parity_realweights.py --bf16-source ...    # BF16 same-repo
    python tests/test_glm52_moe_slice_parity_realweights.py \
        --hf-repo zai-org/GLM-5.2 ...   # FP8 TND slice vs BF16 HF reference

The CLI reads ``model.safetensors.index.json`` from the checkpoint repo,
downloads ONLY the shards containing ``model.embed_tokens``,
``model.layers.0..N-1.*``, ``model.norm`` and ``lm_head`` (plus config and
tokenizer files) via ``huggingface_hub.snapshot_download``
(``HF_HUB_ENABLE_HF_TRANSFER=1`` honored natively), writes a sliced
checkpoint (``num_hidden_layers=N``, tensors re-serialized AS-IS — FP8 e4m3 +
``weight_scale_inv`` scales for the FP8 source, plain bf16 for
``--bf16-source``), then runs the same prompt through TND (dequant-on-load
prefill) and HF (bf16, eager) and reports cosine similarity, max-abs diff and
per-position argmax agreement. A single-line JSON summary is printed last on
stdout (machine-greppable: ``grep '^{'``).

Gate: PASS = (a) cos >= 0.999 pooled over positions 1..T-1 AND (b) argmax
agreement at ALL positions including 0; position-0 cos is reported as
``pos0_cos_informational`` but NOT gated (``threshold_positions`` =
``"1..T-1"``). Evidence for skipping position 0 in the cos gate: an fp32
CPU probe on the real BF16 slice (per-layer forward-hook captures of both
models, ``/tmp/glm52_probe.py`` on the A100 box, 2026-07-22) found every
capture — embed through per-layer attention/MLP/layer outputs to final norm
and logits — at cos >= 0.99999, with bit-exact embedding rows, MoE router
expert selections identical at all five positions, and identical pos-0
logits top-5. The model path is therefore numerically exact; the bf16
pos-0 cos ~= 0.9965 profile is the kernel-order rounding floor: position
0's attention output is exactly v_0 (single-element softmax), so it gets
none of the averaging cancellation of per-token bf16 rounding that later
positions enjoy — relative-error amplification, not a defect.

Indexer handling differs by side. The TND-side slice strips
``self_attn.indexer.*`` tensors — TND does not execute the DSA indexer and
its deliberate-skip path is the feature under test. The HF-reference slice
KEEPS the real indexer weights (they live in the same already-selected
shards), so the reference never sees randomly-initialized indexer modules;
HF eager attention with ``index_topk`` (2048) >= seq_len degenerates to full
attention, matching TND's full-attention fallback. Same-repo runs build ONE
slice with the indexer weights included (TND skips, HF loads); cross-source
runs build two slices.

FP8 reference caveat (verified on the A100 run): transformers 5.14's
FineGrainedFP8Quantizer CANNOT load the official GLM-5.2-FP8 checkpoint —
``ValueError: Weight shape (576, 6144) not divisible by scale grid (5, 48)``
on ``kv_a_proj_with_mqa.weight`` (576 = kv_lora_rank 512 + rope 64 is not a
multiple of the 128 block). TND's own dequant-on-load edge-clips and handles
the same FP8 slice fine. The HF reference for FP8 runs therefore comes from
the BF16 checkpoint: pass ``--hf-repo zai-org/GLM-5.2``.

**As pytest**::

    pytest tests/test_glm52_moe_slice_parity_realweights.py -q

- ``TestGlm52SliceParitySyntheticCPU`` runs anywhere: it pushes the tiny
  synthetic FP8 block-quant checkpoint from ``tests/test_model_loader_fp8.py``
  through this file's slice tooling and compares TND vs HF prefill logits on
  CPU (same-repo semantics: one slice, real indexer weights kept).
- ``TestGlm52SliceParityRealWeights`` is the heavy real-weights path, gated
  on (a) CUDA present and (b) the slice shards ALREADY downloaded — set
  ``GLM52_SLICE_CACHE`` to a directory holding config.json + the index +
  tokenizer files + the slice shards, or have them in the default HF cache
  (``huggingface_hub.scan_cache_dir`` is consulted, no network). Otherwise
  the tests SkipTest with the reason. The download itself is the CLI's job;
  the gated tests never fetch 30 GB inside pytest. Sized for a 40 GB card
  (A100-40GB / a2-highgpu-1g): TND pre-stacks MoE experts on CPU before the
  GPU move (the lazy first-forward stack would transiently hold ~47 GB), the
  HF reference runs on CPU (85 GB host RAM), and peak GPU memory is reported
  in the JSON summary.

Requires torch + transformers >= 5.12 + accelerate (transformers' FP8 loader
needs accelerate even when dequantizing to bf16) + safetensors +
huggingface_hub, and the repo's ``python/`` dir (inserted into sys.path
above). Skipped cleanly when those are missing.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)

REPO_FP8 = "zai-org/GLM-5.2-FP8"
REPO_BF16 = "zai-org/GLM-5.2"

INDEX_FILE = "model.safetensors.index.json"
# Tokenizer/config small files fetched alongside the shards (allow_patterns
# silently skips names a repo does not have).
SMALL_FILES = [
    "config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
    "special_tokens_map.json", "chat_template.jinja", "chat_template.json",
]
COS_THRESHOLD = 0.999
SLICE_ENV_VAR = "GLM52_SLICE_CACHE"


def _capabilities_hf_glm() -> tuple[bool, str]:
    """torch + transformers >= 5.12 (glm_moe_dsa) + accelerate (HF fp8 load)."""
    try:
        import torch  # noqa: F401
        import transformers
        from packaging.version import Version
        if Version(transformers.__version__) < Version("5.12"):
            return False, (
                f"transformers {transformers.__version__} < 5.12 "
                f"(glm_moe_dsa reference unavailable)"
            )
        from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import (
            GlmMoeDsaConfig,  # noqa: F401
        )
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
            GlmMoeDsaForCausalLM,  # noqa: F401
        )
        import accelerate  # noqa: F401
        import tnd.model_loader  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


def _capabilities_cuda() -> tuple[bool, str]:
    ok, why = _capabilities_hf_glm()
    if not ok:
        return ok, why
    import torch
    if not torch.cuda.is_available():
        return False, "no CUDA"
    return True, ""


_HF_OK, _HF_SKIP = _capabilities_hf_glm()
_CUDA_OK, _CUDA_SKIP = _capabilities_cuda()


# ----------------------------------------------------------------------
# Shard selection.
# ----------------------------------------------------------------------
def _in_slice(hf_key: str, num_layers: int) -> bool:
    if hf_key.startswith(("model.embed_tokens.", "model.norm.", "lm_head.")):
        return True
    return any(hf_key.startswith(f"model.layers.{i}.") for i in range(num_layers))


def _is_indexer(hf_key: str) -> bool:
    """DSA indexer tensors (incl. their FP8 scales) — TND skips them, HF
    degenerates to full attention for seq_len < index_topk."""
    return ".indexer." in hf_key or ".indexers_proj" in hf_key


def select_shards(weight_map: dict, num_layers: int,
                  include_indexer: bool = False) -> tuple[list, list]:
    """(sorted shard names, kept keys) for the slice.

    ``include_indexer=False`` strips the ``self_attn.indexer.*`` tensors —
    the TND-side slice, whose deliberate-skip path is the feature under test.
    ``include_indexer=True`` keeps them — the HF-reference slice, which loads
    the REAL indexer weights (no random-init pollution; HF eager attention
    with index_topk >= seq_len degenerates to full attention anyway, matching
    TND's full-attention fallback). Indexer tensors live in the same layer
    shards, so the shard set is identical either way.
    """
    kept = [
        k for k in weight_map
        if _in_slice(k, num_layers) and (include_indexer or not _is_indexer(k))
    ]
    shards = sorted({weight_map[k] for k in kept})
    return shards, kept


def _file_sizes(repo: str) -> dict:
    """Per-file byte sizes via the Hub API (files_metadata)."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, files_metadata=True)
    sizes = {}
    for s in info.siblings:
        size = s.size
        if size is None and getattr(s, "lfs", None):
            size = s.lfs.get("size") if isinstance(s.lfs, dict) else getattr(
                s.lfs, "size", None)
        sizes[s.rfilename] = int(size or 0)
    return sizes


def _missing_slice_files(directory: str, num_layers: int) -> list:
    """Files the slice needs that are absent from ``directory`` ([] when the
    directory is a complete slice source)."""
    index_path = os.path.join(directory, INDEX_FILE)
    if not os.path.exists(index_path):
        return [INDEX_FILE]
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]
    # The download must satisfy both sides; indexer-bearing shards included.
    shards, _ = select_shards(weight_map, num_layers, include_indexer=True)
    needed = shards + ["config.json", "tokenizer.json", "tokenizer_config.json"]
    return [n for n in needed if not os.path.exists(os.path.join(directory, n))]


def _locate_slice_source(repo: str, num_layers: int) -> tuple[str | None, str]:
    """(download_dir, detail) for an ALREADY-downloaded slice source, or
    (None, reason). Checks ``$GLM52_SLICE_CACHE`` first, then the default HF
    cache — purely local inspection, never network."""
    env = os.environ.get(SLICE_ENV_VAR)
    if env:
        missing = _missing_slice_files(env, num_layers)
        if missing:
            return None, (
                f"{SLICE_ENV_VAR}={env} is missing {len(missing)} slice "
                f"files, e.g. {missing[:3]}"
            )
        return env, f"{SLICE_ENV_VAR}={env}"
    try:
        from huggingface_hub import scan_cache_dir
        for r in scan_cache_dir().repos:
            if r.repo_id != repo or r.repo_type != "model":
                continue
            for rev in r.revisions:
                snap = str(rev.snapshot_path)
                if not _missing_slice_files(snap, num_layers):
                    return snap, f"HF cache snapshot {rev.commit_hash[:8]}"
    except Exception as e:
        return None, f"HF cache scan failed: {e}"
    return None, (
        f"slice shards for {repo} (layers={num_layers}) not found in the "
        f"local HF cache; run this file as a CLI to download them, or set "
        f"{SLICE_ENV_VAR}"
    )


# ----------------------------------------------------------------------
# Slice assembly.
# ----------------------------------------------------------------------
def write_slice(download_dir: str, out_dir: str, weight_map: dict,
                shards: list, kept: list, num_layers: int) -> None:
    """Re-serialize the kept tensors shard-by-shard (as-is: FP8+scales stay
    FP8+scales, bf16 stays bf16) and write the truncated config."""
    from safetensors.torch import load_file, save_file

    os.makedirs(out_dir, exist_ok=True)
    kept_set = set(kept)
    new_map: dict[str, str] = {}
    total_size = 0
    for shard in shards:
        src = load_file(os.path.join(download_dir, shard), device="cpu")
        selected = {k: v for k, v in src.items() if k in kept_set}
        assert selected, f"no slice tensors found in {shard}"
        missing = [k for k in kept_set if weight_map[k] == shard and k not in src]
        assert not missing, f"{shard}: index lists keys absent from file: {missing}"
        del src
        save_file(selected, os.path.join(out_dir, shard))
        total_size += sum(t.numel() * t.element_size() for t in selected.values())
        for k in selected:
            new_map[k] = shard
        print(f"slice: wrote {shard} ({len(selected)} tensors)", file=sys.stderr)

    with open(os.path.join(out_dir, INDEX_FILE), "w") as f:
        json.dump({"metadata": {"total_size": total_size},
                   "weight_map": new_map}, f)

    with open(os.path.join(download_dir, "config.json")) as f:
        cfg = json.load(f)
    cfg["num_hidden_layers"] = num_layers
    # Per-layer list fields must agree with the truncated depth.
    for field in ("mlp_layer_types", "indexer_types"):
        if isinstance(cfg.get(field), list):
            cfg[field] = cfg[field][:num_layers]
    # The slice ships no MTP-layer tensors; keep HF from building the module.
    if "num_nextn_predict_layers" in cfg:
        cfg["num_nextn_predict_layers"] = 0
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    for name in SMALL_FILES:
        # config.json is NOT copied — the patched (truncated) one was written
        # above; copying the original would silently undo the depth trim.
        if name == "config.json":
            continue
        src = os.path.join(download_dir, name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out_dir, name))


# ----------------------------------------------------------------------
# Forward passes + comparison.
# ----------------------------------------------------------------------
def tnd_prefill_logits(model, cfg, token_ids, device, dtype):
    """One prefill through the TND model (paged MLA cache), mirroring how
    tests/test_glm_moe_dsa_parity.py drives prefill logits."""
    import torch
    from tnd.kv_cache import MLAPagedKVCache

    T = token_ids.shape[0]
    num_blocks = max(4, T // 16 + 2)
    cache = MLAPagedKVCache(
        num_layers=cfg.num_hidden_layers, num_blocks=num_blocks, block_size=16,
        kv_lora_rank=cfg.kv_lora_rank,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        dtype=dtype, device=device,
    )
    with torch.inference_mode():
        return model(
            token_ids=token_ids.to(device),
            positions=torch.arange(T, dtype=torch.long, device=device),
            kv_cache=cache,
            slot_mapping=torch.arange(T, dtype=torch.int32, device=device),
            block_table=torch.zeros(1, 1, dtype=torch.int32, device=device),
            seq_lens=torch.tensor([T], dtype=torch.int32, device=device),
            query_start_loc=torch.tensor([0, T], dtype=torch.int32, device=device),
            num_decodes=0,
            num_prefills=1,
            max_seq_len=T,
        )


def hf_logits(out_dir: str, token_ids, device):
    import torch
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(
        out_dir, torch_dtype=torch.bfloat16, attn_implementation="eager",
    )
    hf.eval().to(device)
    with torch.inference_mode():
        out = hf(input_ids=token_ids.unsqueeze(0).to(device), use_cache=False)
    return out.logits[0]


def _prestack_moe_experts(model) -> int:
    """Stack + free every ``DeepseekMoE``'s per-expert Linears while the model
    is still on CPU; returns the number of MoE layers stacked.

    ``DeepseekMoE._ensure_stacked`` otherwise runs on the FIRST CUDA forward
    and transiently holds BOTH the per-expert Linears and the stacked w1/w2
    (~28+19 GB for the 4-layer slice → OOM on a 40 GB card). Stacking on CPU
    lets host RAM absorb the transient; ``_stacked=True`` then prevents the
    on-GPU re-stack, and ``.to("cuda")`` moves only the resident weights.
    Only valid when the target device is CUDA: with the experts freed, the
    CPU naive path (``_forward_naive``) is no longer reachable.
    """
    from tnd.models.deepseek import DeepseekMoE

    n = 0
    for module in model.modules():
        if isinstance(module, DeepseekMoE):
            module.process_weights_after_loading(free_experts=True)
            n += 1
    return n


def run_parity(tnd_dir: str, hf_dir: str, tnd_repo: str, hf_repo: str,
               num_layers: int, prompt: str, device: str,
               max_new_tokens: int) -> dict:
    """TND-vs-HF prefill logits comparison on written slices; returns the
    summary dict the CLI prints and the tests assert on.

    ``tnd_dir`` / ``hf_dir`` may be the same directory (same-repo runs: one
    slice with real indexer weights serves both — TND deliberately skips
    them, HF loads them). For FP8 TND runs ``hf_dir`` should be a BF16-source
    slice: transformers 5.14's FineGrainedFP8Quantizer cannot load the
    official FP8 checkpoint at all (``Weight shape (576, 6144) not divisible
    by scale grid`` on kv_a_proj_with_mqa — 576 = kv_lora_rank 512 + rope 64
    is not a multiple of the 128 block), so the HF reference comes from the
    BF16 checkpoint.

    Memory discipline for a 40 GB card: the TND side loads on CPU, pre-stacks
    the MoE experts there (CUDA targets only), then moves ~28 GB resident to
    the GPU; the HF reference runs on CPU (host RAM, 85 GB on the a2 box), so
    the GPU peak is the TND side alone. Peak GPU memory is reported in the
    summary (None on CPU runs).
    """
    import torch
    from transformers import AutoTokenizer
    from tnd.model_loader import load_model

    tokenizer = AutoTokenizer.from_pretrained(tnd_dir)
    token_ids = tokenizer(prompt, return_tensors="pt").input_ids[0]
    T = token_ids.shape[0]

    with open(os.path.join(tnd_dir, "config.json")) as f:
        slice_cfg = json.load(f)
    index_topk = slice_cfg.get("index_topk")
    if index_topk is not None:
        # With index_topk >= seq_len, HF's eager DSA indexer selects every
        # position and degenerates to the full causal attention TND computes.
        assert T < index_topk, (
            f"seq_len {T} >= index_topk {index_topk}: HF eager would run "
            "genuinely sparse attention and the comparison is invalid")

    print(f"loading slice through TND (device={device}) ...", file=sys.stderr)
    tnd_model, tnd_cfg = load_model(tnd_dir, dtype="bfloat16", device="cpu")
    moe_prestacked = 0
    if device == "cuda":
        moe_prestacked = _prestack_moe_experts(tnd_model)
        print(f"pre-stacked {moe_prestacked} MoE layer(s) on CPU "
              f"(freed per-expert Linears before the GPU move)",
              file=sys.stderr)
        torch.cuda.reset_peak_memory_stats()
    tnd_model = tnd_model.to(device)
    got = tnd_prefill_logits(
        tnd_model, tnd_cfg, token_ids, device, torch.bfloat16).float().cpu()
    gpu_peak = (
        int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
    )
    del tnd_model
    if device == "cuda":
        torch.cuda.empty_cache()

    print("loading slice through HF (bf16, eager, CPU) ...", file=sys.stderr)
    ref = hf_logits(hf_dir, token_ids, "cpu").float().cpu()

    assert ref.shape == got.shape, f"logits shape mismatch: {ref.shape} vs {got.shape}"
    max_abs = (ref - got).abs().max().item()
    ref_arg = ref.argmax(-1)
    got_arg = got.argmax(-1)
    agree = int((ref_arg == got_arg).sum().item())

    # Gate: cos pooled over positions 1..T-1 AND argmax agreement at ALL
    # positions (including 0). Position 0's cos is REPORTED, not gated — the
    # fp32 probe (see module docstring) proved the model path is numerically
    # exact and pos-0's bf16 dip is the rounding floor: its attention output
    # is exactly v_0 (single-element softmax), so it gets no averaging
    # cancellation of per-token bf16 rounding that later positions enjoy.
    cos_pos0 = torch.nn.functional.cosine_similarity(
        ref[:1].reshape(1, -1), got[:1].reshape(1, -1), dim=-1).item()
    if T > 1:
        cos = torch.nn.functional.cosine_similarity(
            ref[1:].reshape(1, -1), got[1:].reshape(1, -1), dim=-1).item()
        threshold_positions = "1..T-1"
    else:  # degenerate single-token prompt: gate on what exists
        cos = cos_pos0
        threshold_positions = "all"

    tail = max(1, min(max_new_tokens, T))
    per_position = []
    for i in range(T - tail, T):
        c = torch.nn.functional.cosine_similarity(
            ref[i].unsqueeze(0), got[i].unsqueeze(0), dim=-1).item()
        per_position.append({
            "pos": i,
            "cos": round(c, 6),
            "max_abs": round((ref[i] - got[i]).abs().max().item(), 6),
            "argmax_ref": int(ref_arg[i]),
            "argmax_tnd": int(got_arg[i]),
            "argmax_match": bool(ref_arg[i] == got_arg[i]),
        })

    verdict = "PASS" if (cos >= COS_THRESHOLD and agree == T) else "FAIL"
    return {
        "repo": tnd_repo,  # back-compat: the TND-side source
        "tnd_repo": tnd_repo,
        "hf_repo": hf_repo,
        "layers": num_layers,
        "slice_dir": tnd_dir,
        "hf_slice_dir": hf_dir,
        "tnd_device": device,
        "hf_device": "cpu",
        "moe_prestacked": moe_prestacked,
        "gpu_peak_bytes": gpu_peak,
        "gpu_peak_gib": (round(gpu_peak / 1024 ** 3, 2)
                         if gpu_peak is not None else None),
        "prompt": prompt,
        "seq_len": T,
        "cos": round(cos, 6),
        "pos0_cos_informational": round(cos_pos0, 6),
        "max_abs": round(max_abs, 6),
        "argmax_agree": f"{agree}/{T}",
        "per_position_tail": per_position,
        "threshold": COS_THRESHOLD,
        "threshold_positions": threshold_positions,
        "verdict": verdict,
    }


# ----------------------------------------------------------------------
# Pytest: cheap synthetic end-to-end (any host) + gated real-weights path.
# ----------------------------------------------------------------------
@unittest.skipUnless(_HF_OK, _HF_SKIP)
class TestGlm52SliceParitySyntheticCPU(unittest.TestCase):
    """Cheap end-to-end on any host: build the tiny synthetic FP8 block-quant
    GLM checkpoint (helpers shared with tests/test_model_loader_fp8.py), push
    it through THIS file's slice tooling (select_shards -> write_slice), and
    compare TND vs HF prefill logits on CPU. The exact smoke validated during
    development (cos = 0.999981)."""

    def test_glm52_slice_pipeline_parity_cpu(self):
        import torch
        import test_model_loader_fp8 as fp8h

        TC = fp8h.TestFp8LoaderEndToEnd
        TC.setUpClass()
        self.addCleanup(TC.doClassCleanups)
        helper = TC()
        tensors, _, _, mntc = helper._fp8_tensors("amax")

        with tempfile.TemporaryDirectory() as src, \
                tempfile.TemporaryDirectory() as out_dir:
            helper._write_checkpoint(src, tensors, mntc, sharded=True)

            with open(os.path.join(src, INDEX_FILE)) as f:
                weight_map = json.load(f)["weight_map"]
            # TND-style selection strips indexer tensors; HF-style keeps them.
            _, kept_strip = select_shards(weight_map, 2)
            self.assertFalse(
                any(".indexer." in k for k in kept_strip),
                "indexer tensors leaked into the TND-side slice selection",
            )
            shards, kept = select_shards(weight_map, 2, include_indexer=True)
            self.assertTrue(
                any(".indexer." in k for k in kept),
                "indexer tensors missing from the HF-side slice selection",
            )
            # Same-repo semantics: ONE slice with real indexer weights serves
            # both sides (TND deliberately skips them, HF loads them).
            write_slice(src, out_dir, weight_map, shards, kept, 2)
            with open(os.path.join(out_dir, "config.json")) as f:
                sliced = json.load(f)
            self.assertEqual(sliced["num_hidden_layers"], 2)
            slice_index = json.load(
                open(os.path.join(out_dir, INDEX_FILE)))["weight_map"]
            self.assertTrue(any(".indexer." in k for k in slice_index),
                            "sliced checkpoint lost the real indexer weights")

            # Depth trim: a 1-layer slice drops the MoE layer and truncates
            # the per-layer config lists to match.
            with tempfile.TemporaryDirectory() as one_layer:
                shards1, kept1 = select_shards(weight_map, 1)
                self.assertFalse(
                    any(k.startswith("model.layers.1.") for k in kept1))
                write_slice(src, one_layer, weight_map, shards1, kept1, 1)
                with open(os.path.join(one_layer, "config.json")) as f:
                    sliced1 = json.load(f)
                self.assertEqual(sliced1["num_hidden_layers"], 1)
                self.assertEqual(sliced1["mlp_layer_types"], ["dense"])
                self.assertEqual(sliced1["indexer_types"], ["full"])

            token_ids = torch.randint(
                0, 256, (10,), generator=torch.Generator().manual_seed(7))
            from tnd.model_loader import load_model
            model, cfg = load_model(out_dir, dtype="bfloat16", device="cpu")
            got = tnd_prefill_logits(
                model, cfg, token_ids, "cpu", torch.bfloat16).float().cpu()
            ref = hf_logits(out_dir, token_ids, "cpu").float().cpu()

        cos_tail = torch.nn.functional.cosine_similarity(
            ref[1:].reshape(1, -1), got[1:].reshape(1, -1), dim=-1).item()
        cos_pos0 = torch.nn.functional.cosine_similarity(
            ref[:1].reshape(1, -1), got[:1].reshape(1, -1), dim=-1).item()
        max_abs = (ref - got).abs().max().item()
        agree = int((ref.argmax(-1) == got.argmax(-1)).sum().item())
        T = token_ids.shape[0]
        self.assertGreaterEqual(
            cos_tail, COS_THRESHOLD,
            f"cos(1..T-1) {cos_tail:.6f} < {COS_THRESHOLD} "
            f"(pos0 cos {cos_pos0:.6f} informational, "
            f"max_abs {max_abs:.6f}, argmax {agree}/{T})",
        )
        self.assertEqual(agree, T, f"argmax agreement {agree}/{T}")


@unittest.skipUnless(_CUDA_OK, _CUDA_SKIP)
class TestGlm52SliceParityRealWeights(unittest.TestCase):
    """Real-weights slice parity (layers 0..3 = 3 dense + 1 MoE) on CUDA.

    Gated on the slice shards being ALREADY downloaded — ``$GLM52_SLICE_CACHE``
    or the default HF cache; otherwise SkipTest with the reason. The download
    is the CLI's job (see module docstring); these tests never fetch ~30 GiB
    inside pytest. Sized for a 40 GB card: TND pre-stacks MoE experts on CPU
    before the GPU move, HF reference stays on CPU, GPU peak is asserted only
    implicitly via the comparison succeeding (and reported in the summary).
    """

    LAYERS = 4
    PROMPT = "The capital of France is"

    def _locate_or_skip(self, repo: str) -> str:
        download_dir, detail = _locate_slice_source(repo, self.LAYERS)
        if download_dir is None:
            self.skipTest(detail)
        return download_dir

    def _slice(self, download_dir: str, include_indexer: bool) -> str:
        with open(os.path.join(download_dir, INDEX_FILE)) as f:
            weight_map = json.load(f)["weight_map"]
        shards, kept = select_shards(weight_map, self.LAYERS,
                                     include_indexer=include_indexer)
        out_dir = tempfile.mkdtemp(prefix="glm52-slice-test-")
        self.addCleanup(shutil.rmtree, out_dir, ignore_errors=True)
        write_slice(download_dir, out_dir, weight_map, shards, kept,
                    self.LAYERS)
        return out_dir

    def _assert_parity(self, tnd_dir, hf_dir, tnd_repo, hf_repo) -> dict:
        summary = run_parity(tnd_dir, hf_dir, tnd_repo, hf_repo, self.LAYERS,
                             self.PROMPT, device="cuda", max_new_tokens=16)
        self.assertEqual(
            summary["verdict"], "PASS",
            f"TND({tnd_repo}) vs HF({hf_repo}): "
            f"cos({summary['threshold_positions']}) {summary['cos']:.6f} "
            f"(threshold {COS_THRESHOLD}), "
            f"argmax {summary['argmax_agree']}, "
            f"pos0_cos {summary['pos0_cos_informational']:.6f} "
            f"(informational), max_abs {summary['max_abs']}",
        )
        return summary

    def test_glm52_fp8_slice_parity_realweights(self):
        """FP8 TND slice vs BF16-source HF reference.

        Gate: cos >= 0.999 over positions 1..T-1 + argmax at all positions
        (pos-0 cos informational only — see module docstring for the fp32
        probe evidence).

        The HF side cannot come from the FP8 checkpoint: transformers 5.14's
        FineGrainedFP8Quantizer rejects it (``Weight shape (576, 6144) not
        divisible by scale grid (5, 48)`` on kv_a_proj_with_mqa — 576 =
        kv_lora_rank 512 + rope 64 is not a multiple of the 128 block). TND's
        own dequant-on-load edge-clips and handles it fine.
        """
        tnd_dl = self._locate_or_skip(REPO_FP8)
        hf_dl = self._locate_or_skip(REPO_BF16)
        self._assert_parity(
            self._slice(tnd_dl, include_indexer=False),
            self._slice(hf_dl, include_indexer=True),
            REPO_FP8, REPO_BF16,
        )

    def test_glm52_bf16_slice_parity_realweights(self):
        """Same-repo BF16: ONE slice with the real indexer weights serves
        both sides (TND deliberately skips them, HF loads them).

        Gate: cos >= 0.999 over positions 1..T-1 + argmax at all positions
        (pos-0 cos informational only — see module docstring)."""
        dl = self._locate_or_skip(REPO_BF16)
        out = self._slice(dl, include_indexer=True)
        self._assert_parity(out, out, REPO_BF16, REPO_BF16)


# ----------------------------------------------------------------------
# CLI.
# ----------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=None,
                   help=f"checkpoint repo (default {REPO_FP8}; "
                        f"--bf16-source switches the default to {REPO_BF16})")
    p.add_argument("--bf16-source", action="store_true",
                   help=f"slice from the BF16 source {REPO_BF16} instead of FP8")
    p.add_argument("--hf-repo", default=None,
                   help="repo for the HF-reference slice (default: same as "
                        "--repo). For FP8 TND runs pass the BF16 checkpoint, "
                        "e.g. --hf-repo zai-org/GLM-5.2 — transformers 5.14's "
                        "FineGrainedFP8Quantizer cannot load the official FP8 "
                        "checkpoint (kv_a_proj_with_mqa [576, 6144] is not "
                        "divisible by the 128-block scale grid). When it "
                        "differs from --repo, two slices are built: TND from "
                        "--repo (indexer stripped) and HF from --hf-repo "
                        "(real indexer weights kept).")
    p.add_argument("--layers", type=int, default=4,
                   help="number of decoder layers to keep (default 4)")
    p.add_argument("--out", default=None,
                   help="output dir for the sliced checkpoint (default: a temp dir)")
    p.add_argument("--prompt", default="The capital of France is",
                   help="prompt for the logits comparison")
    p.add_argument("--max-new-tokens", type=int, default=16,
                   help="per-position metrics are detailed for the last N "
                        "prompt-logit positions (the generation-relevant tail); "
                        "overall cos/max-abs always cover all positions")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"),
                   help="compute device (default: auto -> cuda if available)")
    p.add_argument("--dry-run", action="store_true",
                   help="print the shard list + total bytes for --layers and exit "
                        "(downloads only config.json + the index json)")
    return p.parse_args()


def _dry_run(repo: str, num_layers: int) -> int:
    from huggingface_hub import hf_hub_download

    index_path = hf_hub_download(repo, INDEX_FILE)
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]
    shards, kept = select_shards(weight_map, num_layers, include_indexer=True)
    sizes = _file_sizes(repo)
    shard_bytes = sum(sizes.get(s, 0) for s in shards)
    small = [f for f in SMALL_FILES + [INDEX_FILE] if f in sizes]
    small_bytes = sum(sizes[f] for f in small)
    summary = {
        "repo": repo,
        "layers": num_layers,
        "kept_tensors": len(kept),
        "num_shards": len(shards),
        "shards": [{"file": s, "bytes": sizes.get(s, 0)} for s in shards],
        "shard_bytes": shard_bytes,
        "small_files": small,
        "small_bytes": small_bytes,
        "total_bytes": shard_bytes + small_bytes,
        "total_gib": round((shard_bytes + small_bytes) / (1024 ** 3), 2),
    }
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    args = _parse_args()
    if args.layers < 1:
        raise SystemExit("--layers must be >= 1")
    repo = args.repo or (REPO_BF16 if args.bf16_source else REPO_FP8)
    hf_repo = args.hf_repo or repo
    same_source = hf_repo == repo
    print(f"repo={repo} hf_repo={hf_repo} layers={args.layers} "
          f"HF_HUB_ENABLE_HF_TRANSFER={os.environ.get('HF_HUB_ENABLE_HF_TRANSFER', '0')} "
          f"{SLICE_ENV_VAR}={os.environ.get(SLICE_ENV_VAR, '<unset>')}",
          file=sys.stderr)

    if args.dry_run:
        return _dry_run(repo, args.layers)

    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Resolve the TND-side download source: an explicit pre-downloaded
    # directory wins ($GLM52_SLICE_CACHE covers --repo only); otherwise fetch
    # (only) the slice shards via the hub client. Same-source runs build ONE
    # slice WITH the real indexer weights (TND deliberately skips them, HF
    # loads them); cross-source runs strip indexer keys from the TND slice
    # and keep them on the HF-reference slice.
    env = os.environ.get(SLICE_ENV_VAR)
    if env:
        missing = _missing_slice_files(env, args.layers)
        if missing:
            raise SystemExit(
                f"{SLICE_ENV_VAR}={env} is missing {len(missing)} slice "
                f"files, e.g. {missing[:5]}"
            )
        tnd_download = env
        print(f"using pre-downloaded slice source {tnd_download}", file=sys.stderr)
    else:
        from huggingface_hub import hf_hub_download, snapshot_download

        index_path = hf_hub_download(repo, INDEX_FILE)
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        shards, kept = select_shards(weight_map, args.layers,
                                     include_indexer=same_source)
        print(f"TND slice needs {len(shards)} shards for {len(kept)} tensors",
              file=sys.stderr)
        tnd_download = snapshot_download(
            repo, allow_patterns=shards + SMALL_FILES + [INDEX_FILE])

    with open(os.path.join(tnd_download, INDEX_FILE)) as f:
        weight_map = json.load(f)["weight_map"]
    shards, kept = select_shards(weight_map, args.layers,
                                 include_indexer=same_source)

    out_dir = args.out
    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix="glm52-slice-")
    write_slice(tnd_download, out_dir, weight_map, shards, kept, args.layers)
    print(f"TND slice written to {out_dir}", file=sys.stderr)

    if same_source:
        hf_dir = out_dir
    else:
        from huggingface_hub import hf_hub_download, snapshot_download

        index_path = hf_hub_download(hf_repo, INDEX_FILE)
        with open(index_path) as f:
            hf_weight_map = json.load(f)["weight_map"]
        hf_shards, hf_kept = select_shards(hf_weight_map, args.layers,
                                           include_indexer=True)
        print(f"HF-reference slice needs {len(hf_shards)} shards for "
              f"{len(hf_kept)} tensors (real indexer weights kept)",
              file=sys.stderr)
        hf_download = snapshot_download(
            hf_repo, allow_patterns=hf_shards + SMALL_FILES + [INDEX_FILE])
        hf_dir = (args.out + "-hf") if args.out else tempfile.mkdtemp(
            prefix="glm52-slice-hf-")
        write_slice(hf_download, hf_dir, hf_weight_map, hf_shards, hf_kept,
                    args.layers)
        print(f"HF-reference slice written to {hf_dir}", file=sys.stderr)

    summary = run_parity(out_dir, hf_dir, repo, hf_repo, args.layers,
                         args.prompt, device, args.max_new_tokens)
    print(f"cos({summary['threshold_positions']})={summary['cos']:.6f} "
          f"pos0_cos(informational)={summary['pos0_cos_informational']:.6f} "
          f"max_abs={summary['max_abs']:.6f} "
          f"argmax_agree={summary['argmax_agree']} "
          f"gpu_peak_gib={summary['gpu_peak_gib']} "
          f"-> {summary['verdict']} (threshold {COS_THRESHOLD})",
          file=sys.stderr)
    print(json.dumps(summary))
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
