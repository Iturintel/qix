"""Load a DeepSeek-V4.1 checkpoint into TND's V4.1 module tree.

The tree takes the checkpoint's own parameter names (``deepseek_v41_loader``), so
each key goes to the parameter of the same name. What changes is the format.
Read from the shards' safetensors headers (commit ``2cba9e4``):

| Stored as | Keys | Loaded as |
|---|---|---|
| ``F8_E4M3`` + ``F8_E8M0`` scale per 32x32 block | attention projections, shared experts, indexer ``wq_b``, Engram ``wkv`` | dequantised to the parameter's dtype |
| ``I8``, two FP4 (E2M1) values per byte, low nibble first, + ``F8_E8M0`` scale per 32 inputs | routed experts ``w1``/``w2``/``w3`` | dequantised to the parameter's dtype |
| ``F8_E4M3`` + ``F8_E8M0`` scale per row and 32 columns | Engram tables (``engram.embed``) | as stored: the parameter is FP8 |
| ``BF16`` / ``F32`` | everything else | cast to the parameter's dtype |

A ``.scale`` key loads by name when the tree has a parameter of that name (the
Engram tables). Otherwise it is consumed by its weight's dequantisation. Skipped,
with a count: the vision tower, the image-token routing bias, and the DSpark
draft stages (``mtp.*``) while the tree does not build them.

Under expert parallelism the tree is one rank's share (``V41Model(stacked_experts=
True, engram_shard=(rank, world))``):

- a stacked layer (``ffn.experts_stacked``) takes only the experts this rank owns,
  as stored: packed FP4 bytes and E8M0 scales, no dequantisation. Every other
  expert is skipped with a count. Every local slot must be filled.
- a row-sharded Engram table reads only its rows. ``get_rows(key, lo, hi)``
  reads them without the rest of the table (``safe_open(...).get_slice``), so a
  rank never holds a whole 98 GB table.

Every parameter must be filled, and every kept key must land somewhere. Either
failure raises: a parameter left at its initial value serves wrong tokens without
an error.

Part of the V4.1-Flash model port, Phase 1.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Callable, Iterable, Mapping

import torch
import torch.nn as nn

from tnd.models.deepseek_v41_loader import SKIP, classify_v41_key, scale_partner

__all__ = ["SKIP_DRAFT", "SKIP_OTHER_RANK", "load_v41_checkpoint", "load_v41_state"]

SKIP_DRAFT = "DSpark draft stage (not built in this tree)"
SKIP_OTHER_RANK = "routed expert owned by another EP rank"
_FP8_BLOCK = 32
_EXPERT = re.compile(r"^(layers\.\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")


def _dequant_fp8(w: torch.Tensor, scale: torch.Tensor, key: str) -> torch.Tensor:
    from tnd.models.deepseek_v4_quant import dequant_fp8_block_e8m0
    want = (-(-w.shape[0] // _FP8_BLOCK), -(-w.shape[1] // _FP8_BLOCK))
    if tuple(scale.shape) != want:
        raise ValueError(f"{key}: an FP8 weight {tuple(w.shape)} needs a {want} scale grid "
                         f"(32x32 blocks); the checkpoint has {tuple(scale.shape)}")
    return dequant_fp8_block_e8m0(w, scale, block=(_FP8_BLOCK, _FP8_BLOCK),
                                  out_dtype=torch.float32)


def _dequant_fp4(w: torch.Tensor, scale: torch.Tensor, key: str) -> torch.Tensor:
    from tnd.models.deepseek_v4_quant import dequant_mxfp4
    want = (w.shape[0], w.shape[1] * 2 // _FP8_BLOCK)
    if tuple(scale.shape) != want:
        raise ValueError(f"{key}: a packed FP4 weight {tuple(w.shape)} needs a {want} scale "
                         f"(one per 32 inputs); the checkpoint has {tuple(scale.shape)}")
    return dequant_mxfp4(w, scale, block=_FP8_BLOCK, out_dtype=torch.float32)


def _stacked_owners(model: nn.Module) -> dict:
    """``{"layers.L": (V4StackedExperts, first global expert, n_local)}`` for every
    layer whose routed experts are stacked."""
    out = {}
    for name, mod in model.named_modules():
        st = getattr(mod, "experts_stacked", None)
        if st is not None and name.endswith(".ffn"):
            out[name[: -len(".ffn")]] = (st, int(mod.ep_expert_offset), int(mod.n_routed_local))
    return out


def load_v41_state(model: nn.Module, keys: Iterable[str],
                   get: Callable[[str], torch.Tensor],
                   get_rows: Callable[[str, int, int], torch.Tensor] | None = None) -> dict:
    """Load the checkpoint keys ``keys`` (``get(key)`` returns the stored tensor)
    into ``model``. ``get_rows(key, lo, hi)`` returns rows ``lo:hi`` only; it is
    used for row-sharded Engram tables, and defaults to slicing ``get(key)``.
    Returns ``{"loaded": n, "experts": n, "skipped": {reason: n}}``.

    Raises ``KeyError`` for a kept key with no destination, ``ValueError`` for a
    shape or scale-grid mismatch, ``RuntimeError`` naming the parameters (or the
    local expert slots) no key filled.
    """
    params = dict(model.named_parameters())
    fp8 = _fp8_linears(model)
    rows_of = get_rows or (lambda key, lo, hi: get(key)[lo:hi])
    stacked = _stacked_owners(model)
    assigned: set = set()
    keys = list(keys)
    key_set = set(keys)
    filled: set[str] = set()
    skipped: Counter = Counter()
    for k in keys:
        kind, why = classify_v41_key(k)
        if kind == SKIP:
            skipped[why] += 1
            continue
        m = _EXPERT.match(k)
        if m and m.group(1) in stacked:
            st, first, n_local = stacked[m.group(1)]
            e = int(m.group(2))
            if not first <= e < first + n_local:
                skipped[SKIP_OTHER_RANK] += 1
                continue
            if m.group(4) == "scale":
                continue                      # read with its weight below
            sk = k[: -len(".weight")] + ".scale"
            if sk not in key_set:
                raise ValueError(f"{k}: a packed expert weight without its scale {sk!r}")
            st.assign(e - first, m.group(3), get(k), get(sk))
            assigned.add((m.group(1), e - first, m.group(3)))
            continue
        if k.startswith("mtp.") and k not in params:
            skipped[SKIP_DRAFT] += 1
            continue
        owner = k.rsplit(".", 1)[0]
        if owner in fp8:
            if k.endswith(".scale"):
                continue                      # read with its weight below
            _load_fp8_linear(fp8[owner], k, get(k), get(owner + ".scale")
                             if owner + ".scale" in key_set else None)
            filled.add(k)
            continue
        if k not in params:
            w = scale_partner(k)
            if w is not None and w in params and w in key_set:
                continue                      # consumed by the weight below
            raise KeyError(f"checkpoint key {k!r} has no parameter in this tree")
        p = params[k]
        table = _engram_table_of(model, k)
        if table is not None and table.part < table.num_embeddings:
            # A row shard: rows [lo, hi) of the stored table, zero-padded past its end.
            hi = min(table.hi, table.num_embeddings)
            val = rows_of(k, table.lo, hi)
            if val.dtype != p.dtype or tuple(val.shape[1:]) != tuple(p.shape[1:]):
                raise ValueError(f"{k}: rows {table.lo}:{hi} are {val.dtype} {tuple(val.shape)}, "
                                 f"the shard is {p.dtype} {tuple(p.shape)}")
            with torch.no_grad():
                p[: val.shape[0]].copy_(val.to(p.device))
            filled.add(k)
            continue
        t = get(k)
        if p.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            val = t                           # kept as stored (the Engram tables)
            if val.dtype != p.dtype:
                raise ValueError(f"{k}: the parameter is {p.dtype}, the checkpoint stores {val.dtype}")
        elif t.dtype in (torch.float8_e4m3fn, torch.int8):
            sk = k[: -len(".weight")] + ".scale" if k.endswith(".weight") else None
            if sk is None or sk not in key_set:
                raise ValueError(f"{k}: a {t.dtype} tensor without its scale {sk!r}")
            s = get(sk)
            val = (_dequant_fp8(t, s, k) if t.dtype == torch.float8_e4m3fn
                   else _dequant_fp4(t, s, k)).to(p.dtype)
        else:
            val = t.to(p.dtype)
        if tuple(val.shape) != tuple(p.shape):
            raise ValueError(f"{k}: the parameter is {tuple(p.shape)}, the checkpoint gives "
                             f"{tuple(val.shape)}")
        with torch.no_grad():
            p.copy_(val.to(p.device))
        filled.add(k)
    unfilled = sorted((set(params) | {n + ".weight" for n in fp8}) - filled)
    if unfilled:
        raise RuntimeError(f"{len(unfilled)} parameters were not in the checkpoint, e.g. "
                           f"{unfilled[:5]}; they would serve at their initial values")
    want = {(layer, i, w) for layer, (_st, _f, n) in stacked.items()
            for i in range(n) for w in ("w1", "w2", "w3")}
    missing = sorted(want - assigned)
    if missing:
        raise RuntimeError(f"{len(missing)} local expert weights were not in the checkpoint, "
                           f"e.g. {missing[:5]}; those experts would serve zeros")
    return {"loaded": len(filled), "experts": len(assigned), "skipped": dict(skipped)}


def _fp8_linears(model: nn.Module) -> dict:
    """``{module name: Fp8BlockLinear}``: projections that keep the checkpoint's FP8
    bytes (``V41Model(dense_fp8=True)``). Their ``weight`` / ``scale`` are buffers."""
    from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
    return {n: m for n, m in model.named_modules() if isinstance(m, Fp8BlockLinear)}


def _load_fp8_linear(mod, key: str, w: torch.Tensor, s: torch.Tensor | None) -> None:
    """The stored E4M3 bytes and E8M0 block scales into ``mod`` as they are: no
    dequantisation, so the layer computes the reference's FP8 GEMM on them."""
    if w.dtype != torch.float8_e4m3fn:
        raise ValueError(f"{key}: an FP8 projection's checkpoint weight is {w.dtype}, "
                         "not float8_e4m3fn")
    if s is None:
        raise ValueError(f"{key}: an FP8 weight without its scale")
    if tuple(w.shape) != tuple(mod.weight.shape):
        raise ValueError(f"{key}: the layer is {tuple(mod.weight.shape)}, the checkpoint "
                         f"gives {tuple(w.shape)}")
    if tuple(s.shape) != tuple(mod.scale.shape):
        raise ValueError(f"{key}: the scale grid is {tuple(s.shape)}, the layer's "
                         f"{mod.block}x{mod.block} blocks need {tuple(mod.scale.shape)}")
    with torch.no_grad():
        mod.weight.copy_(w.view(torch.uint8).to(mod.weight.device))
        mod.scale.copy_(s.view(torch.uint8).to(mod.scale.device))
    mod._mx_key = None                        # the MX scale layout is rebuilt from these


def _engram_table_of(model: nn.Module, key: str):
    """The ``EngramTable`` a ``...engram.embed.weight`` / ``.scale`` key belongs to."""
    if ".engram.embed." not in key:
        return None
    return model.get_submodule(key.rsplit(".", 1)[0])


def load_v41_checkpoint(model: nn.Module, snapshot_dir: str) -> dict:
    """``load_v41_state`` over the safetensors shards of ``snapshot_dir``, read
    through ``model.safetensors.index.json``. A weight and its scale may sit in
    different shards; each shard is opened once."""
    from safetensors import safe_open
    with open(os.path.join(snapshot_dir, "model.safetensors.index.json")) as fh:
        where: Mapping[str, str] = json.load(fh)["weight_map"]
    handles: dict = {}

    def handle(key: str):
        shard = where[key]
        if shard not in handles:
            handles[shard] = safe_open(os.path.join(snapshot_dir, shard), framework="pt")
        return handles[shard]

    def get(key: str) -> torch.Tensor:
        return handle(key).get_tensor(key)

    def get_rows(key: str, lo: int, hi: int) -> torch.Tensor:
        return handle(key).get_slice(key)[lo:hi]

    # Shard by shard, so the files are read in order.
    order = sorted(where, key=lambda k: (where[k], k))
    return load_v41_state(model, order, get, get_rows)
