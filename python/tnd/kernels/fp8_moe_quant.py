"""FP8-resident MoE expert quantization — plan-fp8-resident-moe-gemm P0.

One storage format, two sources (plan rule 1): the GLM-5.2 block-FP8 layout —
per-(128x128)-block e4m3 payload plus one fp32 multiplicative scale per block
(the HF ``weight_scale_inv`` semantics: dequant ``w = payload * scale``) — is
emitted by ``quantize_expert_tensor`` for bf16 checkpoints (quantize-at-load)
and loaded verbatim from native FP8 checkpoints (GLM-5.2). The same layout is
consumed in-register by the ``WEIGHT_FP8`` arm of
``tnd.kernels.fused_moe_triton.fused_moe_kernel``.

This module is torch-only (no Triton import) so the loader seam and the host
gates run on any host; the kernel arms live in ``fused_moe_triton.py``.

Contents:
  - ``QuantizeReport`` / ``quantize_expert_tensor``: calibration-free
    per-block amax quantization with a loud per-tensor quality record.
  - ``dequant_probe``: rig/test oracle applying the GLM-5.2 native-checkpoint
    dequant (``tnd.model_loader._dequant_fp8_block``) to resident shards.
  - ``fp8_config_eligible`` / ``check_fp8_operands`` / ``assert_fp8_launch``:
    the host-side loud gates (composition rule 3 — no silent fallback).
  - ``Fp8ExpertResidency``: the loader-side builder that pre-allocates the SoA
    stacks on each ``DeepseekMoE`` and fills them fragment-by-fragment during
    the load walk (streaming: one bf16 fragment in flight, never the shard).
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

FP8_MOE_BLOCK = 128
"""The GLM-5.2 ``weight_block_size`` — the only fp8 expert scale grid."""

_E4M3_MAX = 448.0
"""e4m3 finite max (``kFp8E4M3Max``, docs/quant/ARCHITECTURE.md rule 1)."""


@dataclass
class QuantizeReport:
    """Per-tensor quality record from ``quantize_expert_tensor``.

    ``*_rel_err`` is ``|dequant(quant(w)) - w| / max(|w|, s)`` elementwise —
    the denominator floors at one scale quantum ``s`` so near-zero elements
    (whose ABSOLUTE error is bounded by the block scale, not their own
    magnitude) do not drown the outlier signal the tripwire exists for.
    JSON-serializable via ``to_dict`` for the parity-rig artifacts.
    """

    name: str
    shape: tuple[int, int]
    n_blocks: int
    amax_min: float
    amax_max: float
    max_rel_err: float
    p99_rel_err: float
    mean_rel_err: float

    def to_dict(self) -> dict:
        return asdict(self)


# torch.quantile REFUSES inputs larger than 2**24 elements -- it sorts, and the kernel
# has a hard size cap. Any real weight is bigger: Qwen2.5-7B's gate_proj is
# 18944x3584 = 67.9M, four times over. TinyLlama's 5632x2048 = 11.5M squeaks under,
# which is why the fixture builder worked on a 1.1B model and died on a 7B one.
#
# This is not only a tool problem: `_MoEQuantSink.fill` calls quantize_expert_tensor on
# every expert of a bf16 MoE checkpoint at LOAD time, so a Mixtral-class expert
# ([14336, 4096] = 58.7M) would raise "quantile() input tensor is too large" during
# model loading.
#
# The p99 is a DIAGNOSTIC, not part of the quantization, so a uniform subsample is the
# right answer rather than a slower exact sort. linspace indices (not a stride) because
# the error tensor is 128x128-block structured and a stride can align with that period
# and sample the same position within every block.
_QUANTILE_MAX_ELEMS = 2 ** 24


def _p99_abs(rel: torch.Tensor) -> float:
    """99th percentile of ``rel``, subsampling uniformly when it is too large to sort."""
    flat = rel.reshape(-1)
    if flat.numel() > _QUANTILE_MAX_ELEMS:
        # float64 + clamp: in float32, linspace's endpoint at ~2e7 rounds UP past the
        # last valid index and indexing raises. Caught locally rather than on a node.
        idx = torch.linspace(0, flat.numel() - 1, _QUANTILE_MAX_ELEMS,
                             device=flat.device, dtype=torch.float64)
        flat = flat[idx.long().clamp_(0, flat.numel() - 1)]
    return torch.quantile(flat, 0.99).item()


def quantize_expert_tensor(
    weight: torch.Tensor, name: str = "",
) -> tuple[torch.Tensor, torch.Tensor, QuantizeReport]:
    """Calibration-free per-(128x128)-block e4m3 quantization of one expert
    weight — the exact GLM-5.2 block-quant storage layout.

    Per 128x128 block: ``s = amax / 448`` and ``payload = cast_e4m3(clamp(w /
    s, ±448))`` (satfinite); an all-zero block stores ``s = 1`` and zeros (the
    ``int8_quantize_rows`` all-zero-row precedent). Runs on ``weight.device``;
    the loader streams one fragment at a time.

    Returns ``(payload [N, K] e4m3, scale [N/128, K/128] fp32, report)``.

    Loud abort — no silent fallback — when the tensor is not a 2-D weight
    whose dims are multiples of 128: the fp8 GEMM arm has no edge-tile
    generality (plan alignment constraints).
    """
    if weight.dim() != 2:
        raise RuntimeError(
            f"TND_EXPERT_FP8_RESIDENT: expert tensor {name!r} is "
            f"{weight.dim()}-D, expected a 2-D [N, K] weight."
        )
    n, k = weight.shape
    if n % FP8_MOE_BLOCK or k % FP8_MOE_BLOCK:
        raise RuntimeError(
            f"TND_EXPERT_FP8_RESIDENT: expert tensor {name!r} has shape "
            f"[{n}, {k}], not a multiple of the {FP8_MOE_BLOCK}x{FP8_MOE_BLOCK} "
            "block grid. Remedy: unset TND_EXPERT_FP8_RESIDENT (the default "
            "bf16 path has no such constraint) or use a checkpoint whose MoE "
            "expert dims are multiples of 128 — refusing to quantize with "
            "edge tiles (plan: loud abort, no silent fallback)."
        )
    b = FP8_MOE_BLOCK
    wf = weight.contiguous().to(torch.float32)
    blocks = wf.reshape(n // b, b, k // b, b)
    amax = blocks.abs().amax(dim=(1, 3))                       # [n/b, k/b]
    scale = torch.where(amax > 0, amax / _E4M3_MAX, torch.ones_like(amax))
    payload = (
        (blocks / scale[:, None, :, None])
        .clamp_(-_E4M3_MAX, _E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape(n, k)
    )

    # The quality record: one dequant + reductions at load, never per step.
    scale_exp = (
        scale.repeat_interleave(b, dim=0).repeat_interleave(b, dim=1)
    )
    err = (payload.to(torch.float32) * scale_exp - wf).abs_()
    rel = err / wf.abs().clamp_min(scale_exp)  # floor = one scale quantum
    report = QuantizeReport(
        name=name,
        shape=(n, k),
        n_blocks=scale.numel(),
        amax_min=amax.min().item(),
        amax_max=amax.max().item(),
        max_rel_err=rel.max().item(),
        p99_rel_err=_p99_abs(rel),
        mean_rel_err=rel.mean().item(),
    )
    return payload, scale, report


def dequant_probe(
    payload: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``Fp8ExpertShard -> Weight`` — the rig/test oracle (never in the serve
    path): applies the GLM-5.2 native-checkpoint dequant
    (``tnd.model_loader._dequant_fp8_block``) to resident shards, proving the
    quantize-at-load bundle and a native FP8 checkpoint are the SAME format.
    Accepts one [N, K] tensor or the stacked [E, N, K] shard.
    """
    from tnd.model_loader import _dequant_fp8_block  # lazy: import-cycle-safe

    b = FP8_MOE_BLOCK
    if payload.dim() == 2:
        return _dequant_fp8_block(payload, scale, b, b, out_dtype)
    if payload.dim() == 3 and scale.dim() == 3:
        return torch.stack([
            _dequant_fp8_block(payload[e], scale[e], b, b, out_dtype)
            for e in range(payload.shape[0])
        ])
    raise RuntimeError(
        "dequant_probe expects an [N, K] or [E, N, K] payload with a matching "
        f"scale grid, got payload {tuple(payload.shape)} / scale "
        f"{tuple(scale.shape)}."
    )


def fp8_config_eligible(config: dict) -> bool:
    """True when a fused-MoE tile config keeps every [BK, BN] B-tile inside
    one 128x128 scale block (BLOCK_SIZE_K | 128 and BLOCK_SIZE_N | 128 — the
    tuned 256-tile rows straddle two blocks, plan T0c)."""
    return (
        FP8_MOE_BLOCK % config["BLOCK_SIZE_K"] == 0
        and FP8_MOE_BLOCK % config["BLOCK_SIZE_N"] == 0
    )


def _check_one_operand(name: str, w: torch.Tensor, s: torch.Tensor | None) -> None:
    """The shared payload+scale contract check (composition rule 3)."""
    if s is None:
        raise RuntimeError(
            f"fused_experts_fp8: {name} given without its fp32 block-scale "
            "tensor — the fp8 expert bundle is payload + scale "
            "(TND_EXPERT_FP8_RESIDENT); there is no scale-less fp8 path."
        )
    if w.dtype != torch.float8_e4m3fn:
        raise RuntimeError(
            f"fused_experts_fp8: {name} must be float8_e4m3fn, got {w.dtype}."
        )
    if s.dtype != torch.float32:
        raise RuntimeError(
            f"fused_experts_fp8: {name}_scale must be fp32, got {s.dtype}."
        )
    if w.dim() != 3:
        raise RuntimeError(
            f"fused_experts_fp8: {name} must be the stacked [E, N, K] expert "
            f"payload, got {w.dim()}-D."
        )
    e, n, k = w.shape
    if n % FP8_MOE_BLOCK or k % FP8_MOE_BLOCK:
        raise RuntimeError(
            f"fused_experts_fp8: {name} dims [E={e}, N={n}, K={k}] are not "
            f"multiples of {FP8_MOE_BLOCK} — the 128x128 scale grid requires "
            "it (loader-side loud abort should have caught this first)."
        )
    expected = (e, n // FP8_MOE_BLOCK, k // FP8_MOE_BLOCK)
    if tuple(s.shape) != expected:
        raise RuntimeError(
            f"fused_experts_fp8: {name}_scale shape mismatch for an "
            f"[E={e}, N={n}, K={k}] payload: expected {expected}, got "
            f"{tuple(s.shape)}."
        )


def check_fp8_operands(
    w1: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2: torch.Tensor,
    w2_scale: torch.Tensor | None,
) -> None:
    """Loud host-side operand gate for the fp8 fused-experts drivers — runs
    before any device work so a malformed bundle aborts on the host."""
    _check_one_operand("w1", w1, w1_scale)
    _check_one_operand("w2", w2, w2_scale)


def assert_fp8_launch(
    config: dict, B: torch.Tensor, b_scale: torch.Tensor,
) -> None:
    """Loud launch-time gate for the WEIGHT_FP8 kernel arm: an fp8-eligible
    tile config (BK | 128, BN | 128) plus the payload/scale contract."""
    if not fp8_config_eligible(config):
        raise RuntimeError(
            "fused_moe_kernel(WEIGHT_FP8): tile config "
            f"{{BLOCK_SIZE_N: {config.get('BLOCK_SIZE_N')}, BLOCK_SIZE_K: "
            f"{config.get('BLOCK_SIZE_K')}}} is not fp8-eligible — "
            "BLOCK_SIZE_N and BLOCK_SIZE_K must divide 128 so each [BK, BN] "
            "tile lies inside one 128x128 scale block (a 256-tile straddles "
            "two). Remedy: drop the ineligible tuned row or rerun "
            "benchmarks/tune_moe.py for an fp8-eligible config."
        )
    _check_one_operand("B", B, b_scale)


# ----------------------------------------------------------------------
# Loader-side residency builder (TND_EXPERT_FP8_RESIDENT).
# ----------------------------------------------------------------------
@dataclass
class _MoeRec:
    """One DeepseekMoE's fp8 residency geometry (deduced from meta shapes)."""

    moe: nn.Module
    prefix: str        # "layers.N.mlp.experts."
    n_local: int       # EP local shard size (== n_routed when world == 1)
    two_i: int         # w1 rows per expert  (gate|up)
    k: int             # w1 cols / w2 rows   (hidden)
    i: int             # w2 cols             (moe_intermediate, this rank's)
    i_pad: int = 0     # i rounded up to the 128 block (== i when it already tiles)


@dataclass
class _Slot:
    """Where one routed-expert fragment lands in the SoA stacks."""

    rec: _MoeRec
    e: int             # LOCAL expert index (post EP rewrite)
    frag: str          # "gate" | "up" | "down"
    r0: int            # payload row range [r0, r1) of the per-expert tensor
    r1: int
    cols: int
    pad: int = 0       # zero rows (gate/up) or columns (down) after the real ones


class Fp8ExpertResidency:
    """Builds the FP8-resident routed-expert shard during a load walk.

    Constructed once per load when ``TND_EXPERT_FP8_RESIDENT=1``: scans the
    (meta-device) model for ``DeepseekMoE`` modules, pre-allocates the SoA
    stacks (``w1``/``w1_scale``/``w2``/``w2_scale``) on the target device, and
    attaches them as plain attributes with ``_fp8_resident``/``_stacked`` set —
    plain attributes so ``model.to(dtype)`` and the meta-materialize sweep
    never touch them. ``slot_for``/``fill`` consume routed-expert fragments
    (resident copy from a native FP8 checkpoint — zero compute; otherwise
    quantize-at-load — one bf16 fragment in flight, never the shard).
    ``finalize`` verifies every expected fragment arrived, drops the
    never-materialized per-expert Linears (the ``free_experts`` idiom), and
    leaves the loud ``QuantizeReport`` rollup on
    ``model._fp8_quantize_report`` for the rig.
    """

    def __init__(self, model: nn.Module, device: str, fp8q=None, tp=None) -> None:
        self._model = model
        self._device = device
        # TP SHARD, OR None AT world==1.
        #
        # This class BYPASSES `shard_tensor`: the loader calls `fill()` and
        # `continue`s before the sharding step the dense path uses. That was
        # invisible until TP>1, because at world==1 "no slice" and "the whole
        # tensor" are the same tensor. Measured on 8xB300 (2026-08-24),
        # GLM-5.2-FP8 with TND_EXPERT_FP8_RESIDENT=1:
        #
        #   fragment layers.10.mlp.experts.0.down has payload (6144, 2048) /
        #   scale (48, 16), expected (6144, 256) / (48, 2)
        #
        # 2048/256 = 16/2 = 8 = exactly the world size, on the payload AND its
        # scale grid. Both have to be sliced, on the same axis, and the scale
        # only lands on a tile boundary when the local extent is a multiple of
        # the block.
        self._tp = tp
        self._recs: dict[str, _MoeRec] = {}
        self._pending: dict[str, set[tuple[int, str]]] = {}
        self._reports: list[QuantizeReport] = []
        self._native_tensors = 0
        self._resident_bytes = 0
        if fp8q is not None and (
            (fp8q.block_rows, fp8q.block_cols) != (FP8_MOE_BLOCK, FP8_MOE_BLOCK)
        ):
            raise RuntimeError(
                "TND_EXPERT_FP8_RESIDENT: the checkpoint's fp8 "
                f"weight_block_size is [{fp8q.block_rows}, {fp8q.block_cols}], "
                "but the FP8-resident expert format is exactly the GLM-5.2 "
                f"{FP8_MOE_BLOCK}x{FP8_MOE_BLOCK} block grid (plan rule 1: one "
                "storage format). Remedy: unset TND_EXPERT_FP8_RESIDENT — the "
                "dequant-on-load validation path handles other block sizes — "
                "or use a 128x128 block-quant checkpoint."
            )
        for name, mod in model.named_modules():
            if not _is_routed_moe(mod):
                continue
            rec = self._build(name, mod, device)
            self._recs[rec.prefix] = rec
            self._pending[rec.prefix] = {
                (e, frag)
                for e in range(rec.n_local)
                for frag in ("gate", "up", "down")
            }
        if not self._recs:
            logger.warning(
                "TND_EXPERT_FP8_RESIDENT=1 but the model has no DeepseekMoE "
                "routed-expert modules — the flag is a no-op for this load."
            )

    # -- setup ------------------------------------------------------------
    def _build(self, name: str, moe: nn.Module, device: str) -> _MoeRec:
        ref = moe.experts[0]
        two_i, k = ref.gate_up_proj.weight.shape   # meta shapes: deduce
        kd, i = ref.down_proj.weight.shape         #   (don't store in config)
        # moe_intermediate need not tile the block: it is PADDED below with zero
        # rows of w1 (gate and up each) and zero columns of w2. silu(0) * 0 == 0,
        # so a padded intermediate contributes exactly nothing. DeepSeek-V2-Lite
        # at TP=2 is 1408 / 2 = 704 per rank, which refused here before
        # 2026-12-16. Only the hidden size must tile.
        for what, dim in (("hidden (w1 cols / w2 rows)", k),):
            if dim % FP8_MOE_BLOCK:
                raise RuntimeError(
                    f"TND_EXPERT_FP8_RESIDENT: MoE module {name!r} expert dim "
                    f"{what} = {dim} is not a multiple of {FP8_MOE_BLOCK} — "
                    "w1 [2I, K] / w2 [K, I] must tile the 128x128 block grid. "
                    "Remedy: unset TND_EXPERT_FP8_RESIDENT to load bf16 (the "
                    "default path has no such constraint). Refusing to "
                    "quantize with edge tiles."
                )
        if kd != k or two_i != 2 * i:
            raise RuntimeError(
                f"TND_EXPERT_FP8_RESIDENT: MoE module {name!r} has "
                f"inconsistent expert shapes w1 [2I={two_i}, K={k}] / w2 "
                f"[{kd}, I={i}] (expected w2 rows == K and w1 rows == 2*I)."
            )
        e_loc = moe.n_routed_local
        b = FP8_MOE_BLOCK
        i_pad = -(-i // b) * b
        two_i_pad = 2 * i_pad
        moe.w1 = torch.empty(
            (e_loc, two_i_pad, k), dtype=torch.float8_e4m3fn, device=device)
        moe.w1_scale = torch.empty(
            (e_loc, two_i_pad // b, k // b), dtype=torch.float32, device=device)
        moe.w2 = torch.empty(
            (e_loc, kd, i_pad), dtype=torch.float8_e4m3fn, device=device)
        moe.w2_scale = torch.empty(
            (e_loc, kd // b, i_pad // b), dtype=torch.float32, device=device)
        moe._fp8_resident = True
        moe._stacked = True  # stacks exist at load; _ensure_stacked no-ops
        self._resident_bytes += (
            moe.w1.numel() + moe.w2.numel()
            + 4 * (moe.w1_scale.numel() + moe.w2_scale.numel())
        )
        logger.info(
            "TND_EXPERT_FP8_RESIDENT: %s — %d local experts fp8-resident "
            "(w1 [%d, %d, %d] e4m3, w2 [%d, %d, %d] e4m3, fp32 128x128 scales%s)",
            name, e_loc, e_loc, two_i_pad, k, e_loc, kd, i_pad,
            (f"; moe_intermediate {i} zero-padded to {i_pad}" if i_pad != i else ""),
        )
        return _MoeRec(moe, name + ".experts.", e_loc, two_i, k, i, i_pad)

    # -- per-key routing ----------------------------------------------------
    def slot_for(self, tnd_key: str, fuse_role: str | None) -> _Slot | None:
        """Map a fused-routed tnd_key to its fp8 stack slot, or None when the
        key is not a routed-expert weight (shared experts, router gate, dense
        MLP, attention — all untouched)."""
        anchor = ".experts."
        i = tnd_key.find(anchor)
        if i < 0:
            return None
        prefix = tnd_key[: i + len(anchor)]
        rec = self._recs.get(prefix)
        if rec is None:
            return None
        idx, _, suffix = tnd_key[i + len(anchor):].partition(".")
        if not idx.isdigit():
            return None
        e = int(idx)
        if not 0 <= e < rec.n_local:
            raise RuntimeError(
                f"TND_EXPERT_FP8_RESIDENT: expert index {e} in {tnd_key!r} is "
                f"outside this rank's local shard [0, {rec.n_local}) — the EP "
                "key rewrite and the built shard disagree."
            )
        if suffix == "gate_up_proj.weight":
            if fuse_role not in ("gate", "up"):
                raise RuntimeError(
                    f"TND_EXPERT_FP8_RESIDENT: {tnd_key!r} arrived with "
                    f"unexpected fuse role {fuse_role!r} (gate|up expected)."
                )
            ip = rec.i_pad or rec.i
            r0 = 0 if fuse_role == "gate" else ip
            return _Slot(rec, e, fuse_role, r0, r0 + ip, rec.k, ip - rec.i)
        if suffix == "down_proj.weight":
            ip = rec.i_pad or rec.i
            return _Slot(rec, e, "down", 0, rec.k, ip, ip - rec.i)
        return None

    # -- fragment intake ----------------------------------------------------
    def fill(
        self,
        slot: _Slot,
        store: dict[str, torch.Tensor],
        hf_key: str,
        where: str,
        fp8q,
        compute_dtype: torch.dtype,
    ) -> None:
        """Consume one routed-expert fragment into the SoA stacks.

        Native FP8 checkpoint (converted key): the payload + sibling
        ``weight_scale_inv`` are copied resident — zero compute. Otherwise the
        materialized bf16 fragment is quantized at load (streaming: the bf16
        copy is dropped before the next tensor).
        """
        if fp8q is not None and fp8q.is_converted(hf_key):
            from tnd.model_loader import _FP8_SCALE_SUFFIX  # lazy: cycle-safe

            scale_key = hf_key + _FP8_SCALE_SUFFIX
            scale = store.get(scale_key)
            if scale is None:
                raise RuntimeError(
                    f"FP8 checkpoint: {hf_key!r} is a converted weight (not "
                    "covered by quantization_config.modules_to_not_convert) "
                    f"but its sibling {scale_key!r} is missing from {where}. "
                    "Refusing to guess — the checkpoint is corrupt or uses an "
                    "unsupported FP8 layout."
                )
            payload = store[hf_key]
            if payload.dtype != torch.float8_e4m3fn:
                raise RuntimeError(
                    "TND_EXPERT_FP8_RESIDENT: native payload "
                    f"{hf_key!r} has dtype {payload.dtype}; only "
                    "float8_e4m3fn expert payloads are supported. Remedy: "
                    "unset the flag to use dequant-on-load."
                )
            if scale.dtype in (torch.bfloat16, torch.float16):
                # Qwen3.6-35B-A3B-FP8 stores the block scale in bf16. The
                # upcast is exact: every bf16/fp16 value is an fp32 value.
                scale = scale.to(torch.float32)
            elif scale.dtype != torch.float32:
                raise RuntimeError(
                    "TND_EXPERT_FP8_RESIDENT: native scale "
                    f"{scale_key!r} has dtype {scale.dtype}; fp32, bf16 or "
                    "fp16 weight_scale_inv is required."
                )
            payload, scale = self._tp_slice(slot, payload, scale)
            payload = self._pad(slot, payload)
            self._write(slot, payload, scale)
            self._native_tensors += 1
        else:
            from tnd.model_loader import _materialize_weight  # lazy

            w = _materialize_weight(
                store, hf_key, where, fp8q, compute_dtype
            ).to(self._device)
            # CPU loads (the GLM-rig discipline: load on CPU, then move) must
            # not quantize on CPU — the per-tensor report's full-tensor
            # reductions + p99 sort are minutes per model there. The quantize
            # itself is elementwise-exact (amax is order-independent), so a
            # one-fragment GPU stopover is bit-identical and ~100x faster;
            # the payload/scale return to the residency device after.
            qdev = w.device
            if qdev.type == "cpu" and torch.cuda.is_available():
                qdev = torch.device("cuda", torch.cuda.current_device())
            # Slice BEFORE quantizing. `quantize_expert_tensor` reduces amax
            # per block, and a block that spans ranks would give each rank the
            # full tensor's scale -- numerically different from what a
            # rank-local quantize produces, and silently so.
            w = self._pad(slot, self._tp_slice_dense(slot, w))
            payload, scale, report = quantize_expert_tensor(w.to(qdev), hf_key)
            if qdev != w.device:
                payload = payload.to(w.device)
                scale = scale.to(w.device)
            del w  # streaming: drop the bf16 fragment before the next tensor
            self._write(slot, payload, scale)
            self._reports.append(report)
        self._pending[slot.rec.prefix].discard((slot.e, slot.frag))

    # -- TP slicing -----------------------------------------------------
    #
    # `down` (w2) is the expert's down_proj: [hidden, moe_inter], COLUMN-sharded
    # on moe_inter. `gate`/`up` (w1) are [moe_inter, hidden], ROW-sharded on
    # moe_inter. `slot` already carries this rank's expected extents, so the
    # expectation and the slice cannot drift: we slice to what `_write` will
    # then verify.

    def _tp_axis(self, slot: "_Slot") -> int:
        """0 when the fragment is row-sharded, 1 when column-sharded."""
        return 1 if slot.frag == "down" else 0

    def _tp_slice_dense(self, slot: "_Slot", w: torch.Tensor) -> torch.Tensor:
        """Slice a materialized (bf16) fragment to this rank's extent."""
        tp = self._tp
        if tp is None or getattr(tp, "world", 1) <= 1:
            return w
        axis = self._tp_axis(slot)
        want = (slot.cols if axis == 1 else (slot.r1 - slot.r0)) - slot.pad
        full = w.shape[axis]
        if full == want:
            return w                      # already local
        if full != want * tp.world:
            raise RuntimeError(
                f"TND_EXPERT_FP8_RESIDENT: fragment {slot.frag} axis {axis} is "
                f"{full}, which is neither this rank's {want} nor "
                f"{want} x world {tp.world}. Refusing to slice a tensor the "
                "model geometry does not describe."
            )
        lo = tp.rank * want
        return w[:, lo:lo + want] if axis == 1 else w[lo:lo + want]

    def _pad(self, slot: "_Slot", w: torch.Tensor) -> torch.Tensor:
        """Append ``slot.pad`` zero rows (gate/up) or zero columns (down).

        Zeros, so the padded intermediate is silu(0) * 0 == 0 and the padded
        w2 columns multiply it: the expert's output is unchanged. Works on a
        bf16 fragment (before quantizing) and on a native e4m3 payload, whose
        block-scale grid already covers the partial last tile."""
        if not slot.pad:
            return w
        if slot.frag == "down":
            out = w.new_zeros((w.shape[0], w.shape[1] + slot.pad))
            out[:, : w.shape[1]].copy_(w)
        else:
            out = w.new_zeros((w.shape[0] + slot.pad, w.shape[1]))
            out[: w.shape[0]].copy_(w)
        return out

    def _tp_slice(
        self, slot: "_Slot", payload: torch.Tensor, scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Slice a native e4m3 payload AND its block-scale grid together.

        The grid is one scale per FP8_MOE_BLOCK square, so the scale slice is
        the payload slice divided by the block. A local extent that is not a
        multiple of the block would put a rank's rows inside a scale tile its
        neighbour also needs -- there is no correct slice then, so refuse
        rather than floor.
        """
        tp = self._tp
        if tp is None or getattr(tp, "world", 1) <= 1:
            return payload, scale
        axis = self._tp_axis(slot)
        want = (slot.cols if axis == 1 else (slot.r1 - slot.r0)) - slot.pad
        full = payload.shape[axis]
        if full == want:
            return payload, scale
        if full != want * tp.world:
            raise RuntimeError(
                f"TND_EXPERT_FP8_RESIDENT: native fragment {slot.frag} axis "
                f"{axis} is {full}, neither this rank's {want} nor {want} x "
                f"world {tp.world}."
            )
        b = FP8_MOE_BLOCK
        if want % b != 0:
            raise RuntimeError(
                f"TND_EXPERT_FP8_RESIDENT: this rank's extent {want} is not a "
                f"multiple of the {b}x{b} scale block, so the shard splits a "
                "scale tile and no slice of the grid is correct for it. "
                "Remedy: a world size that divides the expert width into whole "
                "blocks, or unset the flag."
            )
        lo, blo = tp.rank * want, tp.rank * (want // b)
        if axis == 1:
            return payload[:, lo:lo + want], scale[:, blo:blo + want // b]
        return payload[lo:lo + want], scale[blo:blo + want // b]

    def _write(
        self, slot: _Slot, payload: torch.Tensor, scale: torch.Tensor,
    ) -> None:
        rec = slot.rec
        rows = slot.r1 - slot.r0
        b = FP8_MOE_BLOCK
        expect_p = (rows, slot.cols)
        expect_s = (rows // b, slot.cols // b)
        if tuple(payload.shape) != expect_p or tuple(scale.shape) != expect_s:
            raise RuntimeError(
                "TND_EXPERT_FP8_RESIDENT: fragment "
                f"{rec.prefix}{slot.e}.{slot.frag} has payload "
                f"{tuple(payload.shape)} / scale {tuple(scale.shape)}, "
                f"expected {expect_p} / {expect_s} — the checkpoint and the "
                "built model disagree."
            )
        if slot.frag == "down":
            rec.moe.w2[slot.e].copy_(payload)
            rec.moe.w2_scale[slot.e].copy_(scale)
        else:
            rec.moe.w1[slot.e, slot.r0:slot.r1].copy_(payload)
            rec.moe.w1_scale[slot.e, slot.r0 // b: slot.r1 // b].copy_(scale)

    # -- end of load --------------------------------------------------------
    def finalize(self) -> None:
        """Verify the shard is complete, drop the per-expert Linears, and
        leave the loud quality rollup on ``model._fp8_quantize_report``."""
        for prefix, pending in self._pending.items():
            if pending:
                example = sorted(pending)[:4]
                raise RuntimeError(
                    "TND_EXPERT_FP8_RESIDENT: "
                    f"{prefix}* is missing {len(pending)} expert fragments "
                    f"(e.g. {example}) — the checkpoint is corrupt or the EP "
                    "shard walk disagrees with the built model. Refusing to "
                    "serve a partial fp8 shard."
                )
        for rec in self._recs.values():
            rec.moe.experts = None  # meta husks: never materialized
        worst = None
        if self._reports:
            by_layer: dict[str, list[QuantizeReport]] = {}
            for r in self._reports:
                layer = r.name.split(".experts.")[0]
                by_layer.setdefault(layer, []).append(r)
            for layer in sorted(by_layer):
                reps = by_layer[layer]
                logger.info(
                    "FP8 quantize-at-load: %s — %d tensors, worst max_rel_err "
                    "%.4g (mean of maxima %.4g)",
                    layer, len(reps),
                    max(r.max_rel_err for r in reps),
                    sum(r.max_rel_err for r in reps) / len(reps),
                )
            worst = max(self._reports, key=lambda r: r.max_rel_err)
            logger.info(
                "FP8 quantize-at-load: %d tensors, worst %s (max_rel_err "
                "%.4g, p99 %.4g)",
                len(self._reports), worst.name,
                worst.max_rel_err, worst.p99_rel_err,
            )
        logger.info(
            "TND_EXPERT_FP8_RESIDENT: resident expert footprint %.2f GB "
            "(%d quantized, %d native-resident tensors)",
            self._resident_bytes / 1024 ** 3,
            len(self._reports), self._native_tensors,
        )
        self._model._fp8_quantize_report = {
            "quantized_tensors": [r.to_dict() for r in self._reports],
            "native_resident_tensors": self._native_tensors,
            "resident_bytes": self._resident_bytes,
            "worst": worst.to_dict() if worst is not None else None,
        }


def _is_routed_moe(mod: nn.Module) -> bool:
    """Duck-type for ``DeepseekMoE`` (avoids importing the model package)."""
    experts = getattr(mod, "experts", None)
    return (
        getattr(mod, "n_routed_local", None) is not None
        and isinstance(experts, nn.ModuleList)
        and len(experts) > 0
    )
