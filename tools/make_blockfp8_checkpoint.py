#!/usr/bin/env python3
"""Quantize a small HF checkpoint to block-FP8, so testing the wedge is cheap.

WHY THIS EXISTS
---------------
`sglang_tnd`'s block-FP8 route only activates on a checkpoint that ARRIVES
quantized: an e4m3 payload plus an fp32 ``[N/128, K/128]`` grid bound as
``<name>.weight_scale_inv`` (``patch.py::_blockfp8_bundle``). Every checkpoint in
that layout named anywhere in this repo is a 400-700 GiB frontier MoE, so the
only way to ask "does the wedge engage?" was to rent eight GPUs and pull 704 GiB.

That cost ~$580 and 17 hours on 2026-08-18 to discover a one-line packaging bug
(`tnd` not importable in the engine venv). The question is worth about a dollar:
a 1.1B model in this layout is ~1.1 GiB and loads on ONE GPU.

WHY NOT A SYNTHETIC MODEL
-------------------------
`tests/test_fp8_moe_gemm.py` already builds a synthetic tiny GLM in this layout,
and that is right for a unit test. It is wrong for an engagement test: the point
is to prove a REAL engine loads a REAL checkpoint and routes through our kernel,
and a hand-rolled config is exactly where a fake would diverge from sglang's
loader. So this quantizes a published model instead.

WHY TinyLlama IS THE DEFAULT
----------------------------
It is already this repo's standard small model (the `bench_llm.py` invocations in
CLAUDE.md), its dims tile the 128 block grid (hidden 2048, intermediate 5632), and
its merged ``gate_up_proj`` is ``[11264, 2048]`` -- so ``max(N, K) = 11264`` clears
even the DEFAULT ``TND_SGLANG_QUANT_MIN_DIM`` of 8192. The dense route therefore
engages with no environment override, which makes the test a cleaner signal:
nothing had to be relaxed for it to pass.

WHAT IT DOES NOT DO
-------------------
It does not touch experts-as-3-D-stacks (a dense model has none), and it does not
claim the result is a good model. Block-FP8 of a 1.1B model loses accuracy; this
is a WIRING fixture, not a quality artifact. Anything measured on it is
engagement, never a throughput or accuracy verdict.

USAGE
-----
    python3 tools/make_blockfp8_checkpoint.py --out /tmp/tiny-fp8
    python3 tools/make_blockfp8_checkpoint.py \
        --model Qwen/Qwen2.5-0.5B-Instruct --out /tmp/qwen-fp8

Then, on a single GPU:

    python -m sglang.launch_server --model-path /tmp/tiny-fp8 --dtype bfloat16
    # with the wedge:
    TND_SGLANG_ACCEL=1 TND_SGLANG_FP8_WEIGHTS=1 \
      python -c 'import sglang_tnd, runpy; runpy.run_module("sglang.launch_server", run_name="__main__")' \
      --model-path /tmp/tiny-fp8 --dtype bfloat16

and look for ``blockfp8_w8a16_linear LIVE [TND-ROUTE]`` in the server log.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

# RUNNABLE FROM A CHECKOUT, NOT ONLY FROM AN INSTALLED DEB. `tnd` ships to
# /usr/lib/python3/dist-packages on a node, but a developer running this from the
# repo has it at python/tnd. Appending rather than prepending, for the same reason
# the venv fix uses a .pth: an installed copy should win over the source tree.
_REPO_PYTHON = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "python")
if os.path.isdir(os.path.join(_REPO_PYTHON, "tnd")):
    sys.path.append(_REPO_PYTHON)

DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# The scale-block edge. Not a tunable: it is the grid the kernels index against
# (`fp8_moe_quant.FP8_MOE_BLOCK`, and `blockfp8_linear`'s BLOCK_N|128 ∧ BLOCK_K|128
# tile law). A checkpoint on any other grid is refused by the wedge BY NAME.
BLOCK = 128


def _is_convertible_linear(key: str) -> bool:
    """Which state-dict entries become fp8.

    Byte-identical rule to `tests/test_fp8_moe_gemm.py::_is_convertible_linear`,
    which mirrors what real GLM-5.x / DeepSeek-V3 FP8 checkpoints actually do:
    the 2-D Linear weights under attention and MLP, and nothing else. Embeddings,
    the LM head, norms, the MoE router gate and the DSA indexer stay in the model
    dtype -- quantizing a router would change WHICH expert is chosen, not just
    how precisely it computes.
    """
    if not key.endswith(".weight"):
        return False
    if key.startswith(("model.embed_tokens.", "lm_head.")):
        return False
    if "layernorm" in key or "norm.weight" in key:
        return False
    if ".mlp.gate." in key:
        return False
    if ".indexer." in key:
        return False
    return (".self_attn." in key) or (".mlp." in key)


def _load_state_dict(model_path: str):
    """The original weights, plus the local snapshot directory."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    local = (model_path if os.path.isdir(model_path)
             else snapshot_download(model_path))
    shards = sorted(f for f in os.listdir(local) if f.endswith(".safetensors"))
    if not shards:
        raise SystemExit(f"error: no .safetensors in {local}; "
                         f"this tool does not read .bin checkpoints")
    sd = {}
    for shard in shards:
        sd.update(load_file(os.path.join(local, shard)))
    return sd, local


def _config_only(model_path: str) -> dict:
    """Just config.json -- kilobytes, no weights, no torch.

    This is what makes `--dry-run` worth having: the two questions it answers
    ("can this model be block-quantized at all?" and "would the wedge's width
    gate let it engage?") are both answerable from the dims alone, and neither
    is worth a multi-gigabyte download.
    """
    if os.path.isdir(model_path):
        with open(os.path.join(model_path, "config.json")) as fh:
            return json.load(fh)
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(model_path, "config.json")) as fh:
        return json.load(fh)


def _predicted_widths(cfg: dict) -> dict:
    """`max(N, K)` per MLP projection, from the config's dims.

    Llama/Qwen-style naming, which is what a dense small model uses. Attention
    projections are narrower and are covered by the width gate anyway, so the MLP
    pair is what decides whether the wedge engages.
    """
    h = cfg.get("hidden_size")
    i = cfg.get("intermediate_size")
    if not h or not i:
        return {}
    return {"mlp.gate_up_proj [2I, H]": max(2 * i, h),
            "mlp.down_proj [H, I]": max(h, i)}


def _served_widths(sd) -> dict:
    """`max(N, K)` per role AS THE ENGINE WILL BUILD IT, not as stored.

    Only the `_PROJ_NAMES` roles matter, because those are the only modules the
    wedge wraps. The fusion is the whole point: a checkpoint stores `gate_proj`
    and `up_proj` separately, sglang builds them as one `gate_up_proj` whose N is
    their sum, and the width gate is applied to the built module.
    """
    out = {}
    for key in sd:
        if not key.endswith(".weight"):
            continue
        if ".mlp.gate_proj." in key or ".mlp.up_proj." in key:
            n, k = sd[key].shape
            out["gate_up_proj"] = max(out.get("gate_up_proj", 0), max(2 * n, k))
        elif ".mlp.down_proj." in key:
            n, k = sd[key].shape
            out["down_proj"] = max(out.get("down_proj", 0), max(n, k))
        elif ".mlp.gate_up_proj." in key:   # already-fused checkpoints
            out["gate_up_proj"] = max(out.get("gate_up_proj", 0),
                                      max(*sd[key].shape))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"HF id or local dir (default: {DEFAULT_MODEL})")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--dry-run", action="store_true",
                    help="report dims, 128-grid fit and predicted engagement "
                         "from config.json alone -- no weights, no torch")
    args = ap.parse_args(argv)

    if args.dry_run:
        cfg = _config_only(args.model)
        h, i = cfg.get("hidden_size"), cfg.get("intermediate_size")
        print(f"[*] {args.model} (config only)")
        print(f"    hidden_size       : {h}")
        print(f"    intermediate_size : {i}")
        fits = bool(h and i and h % BLOCK == 0 and i % BLOCK == 0)
        print(f"    tiles the {BLOCK}x{BLOCK} grid : {fits}")
        if not fits:
            print(f"    -> cannot be block-quantized; pick a model whose dims "
                  f"are multiples of {BLOCK}", file=sys.stderr)
            return 2
        for name, w in _predicted_widths(cfg).items():
            marks = []
            if w >= 8192:
                marks.append("clears the DEFAULT 8192 floor")
            elif w >= 4096:
                marks.append("needs TND_SGLANG_BLOCKFP8_MIN_DIM<=4096")
            else:
                marks.append("below 4096 -- would be skipped")
            print(f"    {name:26s} max(N,K)={w:<7d} {'; '.join(marks)}")
        print("[*] --dry-run: nothing downloaded, nothing written")
        return 0

    sd, local = _load_state_dict(args.model)

    convertible = [k for k in sorted(sd) if _is_convertible_linear(k)]
    # REFUSE OFF-GRID DIMS UP FRONT, not per-tensor halfway through a write.
    # `quantize_expert_tensor` aborts loudly on a non-128 multiple, which is the
    # right behaviour for one tensor and the wrong behaviour for a checkpoint:
    # a partial output directory looks complete.
    off_grid = [(k, tuple(sd[k].shape)) for k in convertible
                if sd[k].shape[0] % BLOCK or sd[k].shape[1] % BLOCK]
    if off_grid:
        print(f"error: {len(off_grid)} weight(s) do not tile the {BLOCK}x{BLOCK} "
              f"scale grid, so this model cannot be block-quantized:",
              file=sys.stderr)
        for k, shape in off_grid[:6]:
            print(f"  {k} {shape}", file=sys.stderr)
        print("hint: pick a model whose hidden and intermediate sizes are "
              "multiples of 128.", file=sys.stderr)
        return 2

    # THE CHECKPOINT'S SHAPES ARE NOT THE SHAPES THE WEDGE SEES, and reporting
    # the file's is actively misleading. sglang builds `gate_proj` and `up_proj`
    # as ONE MergedColumnParallelLinear named `gate_up_proj`, which is the name
    # `_PROJ_NAMES` matches -- so the served width is the SUM of the two on-disk
    # rows. On TinyLlama that is 5632 on disk and 11264 in the model, which is the
    # difference between "below the 8192 floor, would be skipped" and "clears it".
    # The first draft of this tool printed the on-disk number and warned that
    # nothing would engage; it was wrong.
    served = _served_widths(sd)
    print(f"[*] {args.model}")
    print(f"    convertible 2-D linears : {len(convertible)}")
    print(f"    matched by _PROJ_NAMES  : {len(served)} "
          f"(gate+up fused as the engine builds them)")
    for name, w in sorted(served.items()):
        gate = ("clears the DEFAULT 8192 floor" if w >= 8192
                else "needs TND_SGLANG_BLOCKFP8_MIN_DIM<=4096" if w >= 4096
                else "below 4096 -- would be skipped")
        print(f"      {name:16s} max(N,K)={w:<7d} {gate}")
    clears = sum(1 for w in served.values() if w >= 8192)
    import torch
    from safetensors.torch import save_file

    # PREFER THE REPO'S tnd OVER THE DEB'S, for the fixture builder only.
    #
    # On a bench node `tnd` resolves to /usr/lib/python3/dist-packages/tnd, shipped by
    # the DEB, which lags the working tree. On 2026-08-20 that cost a node: the repo had
    # the fix for `quantile() input tensor is too large` and the DEB did not, so the
    # build failed with a bug that was already fixed.
    #
    # This deliberately does NOT change which `tnd` the engine loads. The wedge imports
    # tnd.kernels inside the serving venv via the .pth, so the kernels UNDER TEST stay
    # the shipped ones -- which is the point of the measurement. Only this dev tool,
    # which merely writes a fixture, uses the checkout.
    _repo_python = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "python")
    if os.path.isdir(os.path.join(_repo_python, "tnd")):
        sys.path.insert(0, _repo_python)
    from tnd.kernels import fp8_moe_quant
    from tnd.kernels.fp8_moe_quant import quantize_expert_tensor
    print(f"[*] quantizer: {fp8_moe_quant.__file__}")
    if clears == 0:
        print("::warning::no _PROJ_NAMES role clears the default 8192 width "
              "floor as the engine will build it; the wedge skips every module "
              "unless TND_SGLANG_BLOCKFP8_MIN_DIM is lowered", file=sys.stderr)

    os.makedirs(args.out, exist_ok=True)
    tensors: dict = {}
    not_converted: list[str] = []
    for key in sorted(sd):
        w = sd[key]
        if _is_convertible_linear(key):
            payload, scale, _report = quantize_expert_tensor(
                w.to(torch.float32), name=key)
            tensors[key] = payload
            tensors[key + "_scale_inv"] = scale
        else:
            tensors[key] = w
            not_converted.append(
                key[: -len(".weight")] if key.endswith(".weight") else key)

    # config.json: copy the original and add the quantization block, rather than
    # synthesising a config. Everything sglang needs to build the model is
    # already correct in the published one; we are only declaring the storage.
    with open(os.path.join(local, "config.json")) as fh:
        cfg = json.load(fh)
    cfg["quantization_config"] = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_block_size": [BLOCK, BLOCK],
        "modules_to_not_convert": sorted(set(not_converted)),
    }
    with open(os.path.join(args.out, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)

    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, os.path.join(args.out, shard))
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as fh:
        json.dump({"metadata": {"total_size": total},
                   "weight_map": {k: shard for k in tensors}}, fh, indent=2)

    # Tokenizer and friends, copied verbatim: sglang needs them and they are not
    # what this tool is changing.
    for name in os.listdir(local):
        if name.startswith("tokenizer") or name in (
                "special_tokens_map.json", "generation_config.json",
                "vocab.json", "merges.txt", "chat_template.jinja"):
            shutil.copy2(os.path.join(local, name),
                         os.path.join(args.out, name))

    print(f"[*] wrote {args.out}  ({total / 2**30:.2f} GiB, "
          f"{len(convertible)} linears in block-FP8)")
    print("[*] this is a WIRING fixture: engagement only, never a throughput "
          "or accuracy verdict")
    return 0


if __name__ == "__main__":
    sys.exit(main())
