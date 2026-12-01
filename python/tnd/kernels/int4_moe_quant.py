"""int4-resident MoE experts from a compressed-tensors ``pack-quantized`` checkpoint.

WHY THE WEIGHTS ARE NEVER DEQUANTIZED. Kimi-K2.7-Code's routed experts are
1.0147 trillion parameters — 472 GiB packed at 4 bits, **1.89 TiB as bf16**.
Its tier-1 shape is 8xB200 (1440 GiB) and tier-2 is 8xH200 (1128 GiB). A
dequantize-at-load path does not fit on either, so there is no "simple version
first": the packed bytes go to HBM and the MoE kernel decodes nibbles
in-register. This module is the loader seam that puts them there.

It is the int4 sibling of ``Fp8ExpertResidency`` in ``fp8_moe_quant.py`` and
follows the same contract: pre-allocate the SoA stacks on each ``DeepseekMoE``
at build time, fill them fragment-by-fragment during the load walk, verify
completeness in ``finalize``, and drop the never-materialized per-expert
Linears. The differences are all consequences of the source being *already*
quantized:

  * **No quantize-at-load arm.** There is nothing to calibrate and no quality
    report — the checkpoint's values are the values. A bf16 checkpoint of the
    same architecture never reaches this class.
  * **Three source tensors per projection**, not two: ``weight_packed``,
    ``weight_scale`` and ``weight_shape``. The third is the only non-inferential
    record of the logical width, so it is read when present.
  * **The nibble encoding is transcoded on write.** compressed-tensors stores
    ``q + 8``; TND's W4A16 kernels read two's complement. Doing it here, once,
    at load, keeps the kernel identical to the one ``csrc/quant/w4a16_gemm.cu``
    already implements. See ``tnd.quant.compressed_tensors.to_tnd_nibbles``.

STACK LAYOUT, mirroring the bf16 ``w1``/``w2`` contract in
``DeepseekMoE.process_weights_after_loading`` so the kernel's indexing is
unchanged apart from the nibble decode:

    w1_packed  [E, 2I, K // 8]   int32     gate rows [0, I), up rows [I, 2I)
    w1_scale   [E, 2I, K // G]   bf16
    w2_packed  [E, K,  I // 8]   int32
    w2_scale   [E, K,  I // G]   bf16

with ``G`` the checkpoint's ``group_size`` (32 for Kimi) and 8 the int4 pack
factor. Packing runs along the last axis of each — the input dim — in both.

TP SHARDING. gate/up shard the OUTPUT dim (rows of ``w1``), which is not the
packed axis, so rows slice freely. ``down`` shards the INPUT dim, which IS the
packed and grouped axis: a local extent that is not a whole number of groups
would split a scale across two ranks and there is no correct slice, so it
refuses rather than floors. For Kimi at TP=8 the extent is 2048/8 = 256 = 8
groups of 32, which is aligned.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn

from tnd.kernels.fp8_moe_quant import _is_routed_moe
from tnd.quant.compressed_tensors import (
    PACKED_SUFFIX,
    SCALE_SUFFIX,
    SHAPE_SUFFIX,
    PackQuantizedConfig,
    logical_width,
    to_tnd_nibbles,
)

logger = logging.getLogger(__name__)

INT4_PACK_FACTOR = 8
"""int4 values per int32 word. Fixed by the format, not a tuning knob."""


def dequantize_stack(
    packed: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode one ``[E, N, K/8]`` packed stack to ``[E, N, K]`` dense.

    NOT a serving path — decoding Kimi's experts this way is the 1.89 TiB the
    whole design exists to avoid. It is the oracle: the values the in-register
    kernel decode must reproduce, expressed in the most obvious possible way so
    a disagreement indicts the kernel and not this.
    """
    from tnd.quant.compressed_tensors import (
        dequantize_group_symmetric,
        unpack_int4_from_int32,
    )

    width = int(scale.shape[-1]) * group_size
    q = unpack_int4_from_int32(packed, width=width, packed_dim=1, biased=False)
    return dequantize_group_symmetric(q, scale, group_size, dtype=dtype)


def w4a16_moe_reference(
    hidden_states: torch.Tensor,   # [T, K]
    w1_packed: torch.Tensor,       # [E, 2I, K/8] int32, gate|up
    w1_scale: torch.Tensor,        # [E, 2I, K/G]
    w2_packed: torch.Tensor,       # [E, K, I/8] int32
    w2_scale: torch.Tensor,        # [E, K, I/G]
    topk_weights: torch.Tensor,    # [T, top_k]
    topk_ids: torch.Tensor,        # [T, top_k]
    group_size: int,
) -> torch.Tensor:                 # [T, K]
    """Reference SwiGLU MoE over packed int4 experts. Correctness definition.

    Runs on CPU with no Triton, which is the point: the GPU arm's parity test
    diffs against this, so "the kernel is right" is a claim about agreement
    with readable torch rather than about the kernel agreeing with itself.

    Deliberately naive — a python loop over (token, slot). Dequantizes ONE
    expert at a time so even the reference never holds the dense stack.
    """
    T, K = hidden_states.shape
    E, two_i, _ = w1_packed.shape
    i_dim = two_i // 2
    top_k = topk_ids.shape[1]
    acc = torch.zeros(T, K, dtype=torch.float32)

    dense1: dict[int, torch.Tensor] = {}
    dense2: dict[int, torch.Tensor] = {}
    for t in range(T):
        for s in range(top_k):
            e = int(topk_ids[t, s])
            if e not in dense1:
                dense1[e] = dequantize_stack(
                    w1_packed[e], w1_scale[e], group_size, torch.float32
                )
                dense2[e] = dequantize_stack(
                    w2_packed[e], w2_scale[e], group_size, torch.float32
                )
            x = hidden_states[t].to(torch.float32)
            gu = dense1[e] @ x                      # [2I]
            act = torch.nn.functional.silu(gu[:i_dim]) * gu[i_dim:]
            acc[t] += float(topk_weights[t, s]) * (dense2[e] @ act)
    return acc.to(hidden_states.dtype)


@dataclass
class _MoeRec:
    """One DeepseekMoE's int4 residency geometry (deduced from meta shapes)."""

    moe: nn.Module
    prefix: str        # "layers.N.mlp.experts."
    n_local: int       # EP local shard size (== n_routed when world == 1)
    two_i: int         # w1 rows per expert  (gate|up)
    k: int             # w1 cols / w2 rows   (hidden)
    i: int             # w2 cols             (moe_intermediate)


@dataclass
class _Slot:
    """Where one routed-expert fragment lands in the packed stacks."""

    rec: _MoeRec
    e: int             # LOCAL expert index (post EP rewrite)
    frag: str          # "gate" | "up" | "down"
    r0: int            # row range [r0, r1) of the stack this fragment fills
    r1: int
    cols: int          # LOGICAL (unpacked) width of the fragment


class Int4ExpertResidency:
    """Builds the int4-resident routed-expert shard during a load walk.

    Constructed once per load when the checkpoint declares compressed-tensors
    ``pack-quantized``. Scans the (meta-device) model for ``DeepseekMoE``
    modules, pre-allocates the packed stacks on the target device and attaches
    them as plain attributes with ``_int4_resident``/``_stacked`` set — plain
    attributes so ``model.to(dtype)`` and the meta-materialize sweep never
    touch them (an int32 payload silently cast to bf16 would be catastrophic
    and shape-legal).
    """

    def __init__(
        self,
        model: nn.Module,
        device: str,
        qcfg: PackQuantizedConfig,
        tp=None,
    ) -> None:
        self._model = model
        self._device = device
        self._qcfg = qcfg
        # TP shard, or None at world == 1. This class BYPASSES `shard_tensor`
        # -- the loader calls `fill()` and `continue`s before the dense path's
        # sharding step -- so the slice has to happen here, on the payload and
        # its scale grid together. Same hazard the fp8 residency documents.
        self._tp = tp
        self._recs: dict[str, _MoeRec] = {}
        self._pending: dict[str, set[tuple[int, str]]] = {}
        self._resident_bytes = 0

        if qcfg.group_size % INT4_PACK_FACTOR != 0:
            raise RuntimeError(
                f"compressed-tensors group_size {qcfg.group_size} is not a "
                f"multiple of the {INT4_PACK_FACTOR}-value int32 word, so a "
                "scale boundary falls inside a packed word and no slice of "
                "the grid is correct. Refusing to load."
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

    # -- build --------------------------------------------------------------
    def _build(self, name: str, moe: nn.Module, device: str) -> _MoeRec:
        ref = moe.experts[0]
        two_i, k = ref.gate_up_proj.weight.shape   # meta shapes: deduce
        kd, i = ref.down_proj.weight.shape         #   (don't store in config)
        g = self._qcfg.group_size
        p = INT4_PACK_FACTOR

        if kd != k or two_i != 2 * i:
            raise RuntimeError(
                f"MoE module {name!r} has inconsistent expert shapes "
                f"w1 [2I={two_i}, K={k}] / w2 [{kd}, I={i}] (expected w2 rows "
                "== K and w1 rows == 2*I)."
            )
        for what, dim in (("hidden (w1 cols)", k), ("moe_intermediate (w2 cols)", i)):
            if dim % g:
                raise RuntimeError(
                    f"MoE module {name!r} expert dim {what} = {dim} is not a "
                    f"multiple of the group_size {g}, so the checkpoint's "
                    "scale grid does not tile it. Refusing to load a shard "
                    "whose last group is ragged."
                )

        e_loc = moe.n_routed_local
        moe.w1_packed = torch.empty(
            (e_loc, two_i, k // p), dtype=torch.int32, device=device)
        moe.w1_scale = torch.empty(
            (e_loc, two_i, k // g), dtype=torch.bfloat16, device=device)
        moe.w2_packed = torch.empty(
            (e_loc, kd, i // p), dtype=torch.int32, device=device)
        moe.w2_scale = torch.empty(
            (e_loc, kd, i // g), dtype=torch.bfloat16, device=device)
        moe._int4_resident = True
        moe._int4_group_size = g
        moe._stacked = True  # stacks exist at load; _ensure_stacked no-ops

        self._resident_bytes += (
            4 * (moe.w1_packed.numel() + moe.w2_packed.numel())
            + 2 * (moe.w1_scale.numel() + moe.w2_scale.numel())
        )
        logger.info(
            "int4-resident: %s — %d local experts "
            "(w1_packed [%d, %d, %d] i32, w2_packed [%d, %d, %d] i32, "
            "bf16 group-%d scales)",
            name, e_loc, e_loc, two_i, k // p, e_loc, kd, i // p, g,
        )
        return _MoeRec(moe, name + ".experts.", e_loc, two_i, k, i)

    # -- per-key routing ----------------------------------------------------
    def slot_for(self, tnd_key: str, fuse_role: str | None) -> _Slot | None:
        """Map a fused routed-expert key to its packed stack slot, or None.

        None means the key is not a routed expert (shared experts, the router
        gate, the dense MLP, attention) and the ordinary dense path owns it.
        Those are exactly the modules ``quantization_config.ignore`` exempts,
        so they arrive as plain bf16 ``.weight`` and must not come here.
        """
        anchor = ".experts."
        at = tnd_key.find(anchor)
        if at < 0:
            return None
        prefix = tnd_key[: at + len(anchor)]
        rec = self._recs.get(prefix)
        if rec is None:
            return None
        idx, _, suffix = tnd_key[at + len(anchor):].partition(".")
        if not idx.isdigit():
            return None
        e = int(idx)
        if not 0 <= e < rec.n_local:
            raise RuntimeError(
                f"int4-resident: expert index {e} in {tnd_key!r} is outside "
                f"this rank's local shard [0, {rec.n_local}) — the EP key "
                "rewrite and the built shard disagree."
            )
        if suffix == "gate_up_proj.weight":
            if fuse_role not in ("gate", "up"):
                raise RuntimeError(
                    f"int4-resident: {tnd_key!r} arrived with unexpected fuse "
                    f"role {fuse_role!r} (gate|up expected)."
                )
            r0 = 0 if fuse_role == "gate" else rec.i
            return _Slot(rec, e, fuse_role, r0, r0 + rec.i, rec.k)
        if suffix == "down_proj.weight":
            return _Slot(rec, e, "down", 0, rec.k, rec.i)
        return None

    @staticmethod
    def packed_source_keys(hf_key: str) -> tuple[str, str, str]:
        """The three checkpoint tensors backing a logical ``.weight``.

        ``hf_key`` is the checkpoint's ``...gate_proj.weight`` spelling, which
        no pack-quantized checkpoint actually contains; the loader synthesises
        it so one remap table serves both formats.
        """
        base = hf_key[: -len(".weight")] if hf_key.endswith(".weight") else hf_key
        return base + PACKED_SUFFIX, base + SCALE_SUFFIX, base + SHAPE_SUFFIX

    # -- fragment intake ----------------------------------------------------
    def fill(
        self,
        slot: _Slot,
        store: dict[str, torch.Tensor],
        hf_key: str,
        where: str,
    ) -> None:
        """Consume one routed-expert fragment into the packed stacks.

        Zero compute beyond the nibble transcode and the TP slice: the
        checkpoint's bytes are the resident bytes.
        """
        packed_key, scale_key, shape_key = self.packed_source_keys(hf_key)
        packed = store.get(packed_key)
        scale = store.get(scale_key)
        if packed is None or scale is None:
            missing = packed_key if packed is None else scale_key
            raise RuntimeError(
                f"pack-quantized checkpoint: {missing!r} is missing from "
                f"{where}. A routed expert needs both {PACKED_SUFFIX} and "
                f"{SCALE_SUFFIX}; refusing to guess."
            )
        shape = store.get(shape_key)

        width = logical_width(
            packed, scale, self._qcfg.group_size, shape, packed_dim=1
        )

        # The checkpoint is UNSHARDED; `slot.cols` is this rank's extent. Only
        # `down` shards its columns, so only `down` may legitimately arrive
        # `world` times wider than the model geometry. Comparing the two
        # without that allowance rejects every TP>1 load of a correct
        # checkpoint -- and comparing them only after the slice would let a
        # genuinely mis-shaped tensor through when world == 1.
        world = getattr(self._tp, "world", 1) if self._tp is not None else 1
        allowed = [slot.cols]
        if self._tp_axis(slot) == 1 and world > 1:
            allowed.append(slot.cols * world)
        if width not in allowed:
            raise RuntimeError(
                f"pack-quantized fragment {slot.rec.prefix}{slot.e}."
                f"{slot.frag} has logical width {width}, but the model "
                f"geometry expects {' or '.join(str(a) for a in allowed)}."
            )

        payload, scale = self._tp_slice(slot, packed, scale, width)
        self._write(slot, payload, scale)
        self._pending[slot.rec.prefix].discard((slot.e, slot.frag))

    # -- TP ------------------------------------------------------------------
    @staticmethod
    def _tp_axis(slot: _Slot) -> int:
        """0 when the fragment is row-sharded, 1 when column-sharded."""
        return 1 if slot.frag == "down" else 0

    def _tp_slice(
        self, slot: _Slot, packed: torch.Tensor, scale: torch.Tensor,
        width: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Slice a packed payload AND its group-scale grid together.

        Axis 0 (gate/up) is the output dim: it is neither packed nor grouped,
        so rows slice one-for-one on both tensors.

        Axis 1 (down) is the input dim, which is BOTH packed 8-to-a-word and
        grouped ``group_size``-to-a-scale. The element extent has to be
        translated into word and group offsets, and a local extent that is not
        a whole number of groups splits a scale between two ranks — there is no
        correct slice then, so it refuses rather than flooring.
        """
        tp = self._tp
        if tp is None or getattr(tp, "world", 1) <= 1:
            return packed, scale

        axis = self._tp_axis(slot)
        g = self._qcfg.group_size
        p = INT4_PACK_FACTOR

        if axis == 0:
            want = slot.r1 - slot.r0
            full = packed.shape[0]
            if full == want:
                return packed, scale
            if full != want * tp.world:
                raise RuntimeError(
                    f"int4-resident: fragment {slot.frag} axis 0 is {full}, "
                    f"neither this rank's {want} nor {want} x world "
                    f"{tp.world}."
                )
            lo = tp.rank * want
            return packed[lo:lo + want], scale[lo:lo + want]

        # axis 1: packed and grouped. Use the caller's logical width when it
        # has one -- `packed.shape[1] * p` rounds a ragged width up to the
        # word, which would misread the shard boundary.
        want = slot.cols
        full_elems = width if width is not None else packed.shape[1] * p
        if full_elems == want:
            return packed, scale
        if full_elems != want * tp.world:
            raise RuntimeError(
                f"int4-resident: fragment {slot.frag} axis 1 holds "
                f"{full_elems} values, neither this rank's {want} nor {want} "
                f"x world {tp.world}."
            )
        if want % g != 0:
            raise RuntimeError(
                f"int4-resident: this rank's extent {want} is not a multiple "
                f"of the group_size {g}, so the shard splits a scale group "
                "and no slice of the grid is correct for it. Remedy: a world "
                "size that divides the expert width into whole groups."
            )
        wlo = tp.rank * (want // p)
        glo = tp.rank * (want // g)
        return (
            packed[:, wlo:wlo + want // p],
            scale[:, glo:glo + want // g],
        )

    # -- write ---------------------------------------------------------------
    def _write(
        self, slot: _Slot, packed: torch.Tensor, scale: torch.Tensor,
    ) -> None:
        rec = slot.rec
        rows = slot.r1 - slot.r0
        g = self._qcfg.group_size
        p = INT4_PACK_FACTOR

        expect_p = (rows, slot.cols // p)
        expect_s = (rows, slot.cols // g)
        if tuple(packed.shape) != expect_p or tuple(scale.shape) != expect_s:
            raise RuntimeError(
                f"int4-resident: fragment {rec.prefix}{slot.e}.{slot.frag} has "
                f"payload {tuple(packed.shape)} / scale {tuple(scale.shape)}, "
                f"expected {expect_p} / {expect_s} — the checkpoint and the "
                "model geometry disagree."
            )
        if packed.dtype is not torch.int32:
            raise RuntimeError(
                f"int4-resident: {rec.prefix}{slot.e}.{slot.frag} payload is "
                f"{packed.dtype}, expected int32. A pack-quantized "
                "weight_packed is always int32; a different dtype means the "
                "tensor was cast somewhere it should not have been."
            )

        # Transcode biased -> two's complement HERE, once. The kernel then
        # reads exactly the encoding csrc/quant/w4a16_gemm.cu writes.
        tnd_packed = to_tnd_nibbles(packed)

        if slot.frag == "down":
            dst_p, dst_s = rec.moe.w2_packed, rec.moe.w2_scale
            dst_p[slot.e].copy_(tnd_packed)
            dst_s[slot.e].copy_(scale)
        else:
            dst_p, dst_s = rec.moe.w1_packed, rec.moe.w1_scale
            dst_p[slot.e, slot.r0:slot.r1].copy_(tnd_packed)
            dst_s[slot.e, slot.r0:slot.r1].copy_(scale)

    # -- finish --------------------------------------------------------------
    def finalize(self) -> None:
        """Verify the shard is complete and drop the per-expert Linears."""
        for prefix, pending in self._pending.items():
            if pending:
                example = sorted(pending)[:4]
                raise RuntimeError(
                    f"int4-resident: {prefix}* is missing {len(pending)} "
                    f"expert fragments (e.g. {example}) — the checkpoint is "
                    "corrupt or the EP shard walk disagrees with the built "
                    "model. Refusing to serve a partial int4 shard."
                )
        for rec in self._recs.values():
            rec.moe.experts = None  # meta husks: never materialized

        logger.info(
            "int4-resident: expert footprint %.2f GiB across %d MoE layers "
            "(dequantized bf16 would be %.2f GiB)",
            self._resident_bytes / 1024 ** 3,
            len(self._recs),
            self._dequantized_bytes() / 1024 ** 3,
        )
        self._model._int4_resident_report = {
            "resident_bytes": self._resident_bytes,
            "dequantized_bytes": self._dequantized_bytes(),
            "moe_layers": len(self._recs),
            "group_size": self._qcfg.group_size,
        }

    def _dequantized_bytes(self) -> int:
        """What bf16 would have cost. Logged because it is the whole argument."""
        total = 0
        for rec in self._recs.values():
            total += 2 * rec.n_local * (rec.two_i * rec.k + rec.k * rec.i)
        return total
