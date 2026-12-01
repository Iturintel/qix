"""Load real DeepSeek-V4 weights into a V4LayerStack.

Pairs each quantised weight with its ``.scale`` sibling and dispatches by tensor
class, because the checkpoint mixes three storage formats:

    experts w1/w2/w3            packed e2m1 + E8M0 block-32   -> dequant_mxfp4
    attention/compressor/indexer  F8_E4M3 + E8M0 block-128x128 -> dequant_fp8_block_e8m0
    norms, gate, embed, hc_*, tid2eid   stored dense           -> copy

WHY THE SCALE CANNOT BE HANDLED AS ITS OWN TENSOR. `remap_v4_key` skips
``*.scale`` because a scale is not a parameter -- it belongs to the weight it
scales. So the walk here is over BASE names, fetching ``<base>.weight`` and
``<base>.scale`` together. A loader that iterated tensors independently would
have to hold every scale until its weight appeared, or vice versa.

PARTIAL LOADS ARE FIRST-CLASS. The dequantised model is far larger than the
checkpoint -- experts are 138 GiB packed and 554 GiB in bf16 -- so a single-GPU
run cannot hold every layer densely. ``layers=`` loads a subset, and the report
says exactly what was filled and what was left at its initial value, so a partial
load is never mistaken for a complete one.
"""
from __future__ import annotations

import json
import os

import re

import torch

from tnd.models.deepseek_v4_loader import remap_v4_key, skip_reason
from tnd.models.deepseek_v4_quant import dequant_fp8_block_e8m0, dequant_mxfp4

__all__ = ["classify", "load_v4_weights"]

# Routed-expert slices: `layers.N.ffn.experts.E.wX.weight` and the MTP block's
# `mtp.0.ffn.experts.E.wX.weight`. Group 1 is the owning block's PREFIX in the
# checkpoint ("layers.N" or "mtp.0"); `_expert_owner` turns it into the module.
_EXPERT_RE = re.compile(r"^(layers\.\d+|mtp\.\d+)\.ffn\.experts\.(\d+)\.(w[123])\.weight$")

# ---- tensor parallelism: which model parameters are a slice of the checkpoint
#
# `tnd.config.V4TpShard` says what this rank holds; these rules say which
# target (a `stack.state_dict()` key) is cut along which dim. Everything not
# listed is replicated: the latent KV path (`wq_a`, `wkv`, the compressors,
# the indexer's own compressor), the gate, the mHC mixers, the embedding, the
# LM head, the norms. Routed experts are not sliced but SELECTED by index
# (`_mine`). The indexer is whole on every rank by default (P1 of
# plan-2026-10-26: it scores this rank's ROWS); under TND_V4_TP_INDEX_HEADS=1
# (P4 of plan-2026-10-19) its query heads shard like the attention's: `wq_b`
# rows by head x index_head_dim, `weights_proj` rows one per head. The two
# indexer rules below apply only then (`tp_slice_spec` skips them when the
# local head count is the global one).
_TP_SLICE_RULES = (
    # (target suffix, dim, width attr, offset attr)
    (".attn.wq_b.weight", 0, "n_heads_local", "head_lo"),          # x head_dim
    (".attn.attn_sink", 0, "n_heads_local", "head_lo"),            # one per head
    (".attn.indexer.wq_b.weight", 0, "index_heads_local", "index_head_lo"),      # x index_head_dim
    (".attn.indexer.weights_proj.weight", 0, "index_heads_local", "index_head_lo"),  # one per head
    (".attn.wo_a.weight", 0, "o_groups_local", "group_lo"),        # x o_lora_rank
    (".attn.wo_b.weight", 1, "o_groups_local", "group_lo"),        # x o_lora_rank
    (".ffn.shared_experts.w1.weight", 0, "shared_inter_local", "inter_lo"),
    (".ffn.shared_experts.w3.weight", 0, "shared_inter_local", "inter_lo"),
    (".ffn.shared_experts.w2.weight", 1, "shared_inter_local", "inter_lo"),
)


def tp_slice_spec(target: str, tp) -> tuple[int, int, int] | None:
    """``(dim, lo, size)`` of the checkpoint tensor this rank keeps for
    ``target`` (a model state_dict key, ``.weight`` or ``.scale``), or None
    when the parameter is replicated. ``tp`` is a `V4TpShard`; world 1 is
    always None. A ``.scale`` target is the block-scale grid of its weight,
    so its slice is the weight's divided by ``tp.quant_block``."""
    if tp is None or tp.world <= 1:
        return None
    key = target
    is_scale = key.endswith(".scale")
    if is_scale:
        key = key[: -len(".scale")] + ".weight"
    for suffix, dim, width_attr, lo_attr in _TP_SLICE_RULES:
        if not key.endswith(suffix):
            continue
        units = int(getattr(tp, width_attr))
        lo = int(getattr(tp, lo_attr))
        if units <= 0:
            return None                      # a model with no indexer: nothing to slice
        if width_attr == "index_heads_local" and units >= int(tp.index_heads_global):
            # Rows mode (the default since 2026-10-26): the indexer is whole on
            # every rank and scores this rank's rows; nothing of it is sliced.
            return None
        if width_attr == "n_heads_local" and units >= int(tp.n_heads_global):
            return None                      # data-parallel attention: the heads are whole
        if width_attr == "o_groups_local" and units >= int(tp.o_groups_global):
            return None                      # ... and so are the output groups
        if width_attr == "n_heads_local" and suffix.endswith("attn_sink"):
            per = 1
        elif width_attr == "n_heads_local":
            per = tp.head_dim
        elif width_attr == "index_heads_local" and suffix.endswith("wq_b.weight"):
            per = int(tp.index_head_dim)
        elif width_attr == "index_heads_local":
            per = 1
        elif width_attr == "o_groups_local":
            per = tp.o_lora_rank
        else:
            per = 1
        lo, size = lo * per, units * per
        if is_scale:
            b = int(tp.quant_block or 0)
            if b <= 0 or lo % b or size % b:
                raise RuntimeError(
                    f"{target}: a block-scale grid cannot be sliced at rows "
                    f"[{lo}, {lo + size}) with block {b}")
            lo, size = lo // b, size // b
        return dim, lo, size
    return None


def tp_slice(t: torch.Tensor, target: str, tp) -> torch.Tensor:
    """``t`` cut to this rank's slice for ``target`` (`tp_slice_spec`), or
    ``t`` itself when the parameter is replicated. Shape errors are the
    caller's to report against the model (the slice is a view)."""
    spec = tp_slice_spec(target, tp)
    if spec is None:
        return t
    dim, lo, size = spec
    if dim >= t.dim() or lo + size > t.shape[dim]:
        raise RuntimeError(
            f"{target}: checkpoint shape {tuple(t.shape)} has no slice "
            f"[{lo}, {lo + size}) on dim {dim}")
    return t.narrow(dim, lo, size)


def tp_local_expert_key(target: str, tp) -> str:
    """A per-expert ModuleList target (``...ffn.experts.<global>.w1.weight``)
    renumbered to this rank's local index. Identity when ``tp`` is None or
    the key is not an expert's."""
    if tp is None or tp.world <= 1:
        return target
    m = re.search(r"\.ffn\.experts\.(\d+)\.", target)
    if m is None:
        return target
    ei = int(m.group(1))
    return target[: m.start(1)] + str(ei - tp.expert_lo) + target[m.end(1):]


def tp_slice_state_dict(full: dict, tp) -> dict:
    """The rank-local state dict of a V4 stack built at world ``tp.world``
    from the FULL stack's state dict: every entry goes through `tp_slice`
    and `tp_local_expert_key`; another rank's experts are dropped. The CPU
    parity rig uses this so it shards with the loader's own rules."""
    out = {}
    for k, v in full.items():
        m = re.search(r"\.ffn\.experts\.(\d+)\.", k)
        if m is not None and tp is not None and tp.world > 1:
            ei = int(m.group(1))
            if not (tp.expert_lo <= ei < tp.expert_lo + tp.n_routed_local):
                continue
        if ".ffn.experts_stacked." in k and tp is not None and tp.world > 1:
            # the stacked experts (`V4StackedExperts`): expert-major tensors,
            # this rank's experts are rows expert_lo .. expert_lo + n_local - 1
            out[k] = v[tp.expert_lo:tp.expert_lo + tp.n_routed_local].clone()
            continue
        out[tp_local_expert_key(k, tp)] = tp_slice(v, k, tp)
    return out


def _expert_owner(stack, prefix: str):
    """The V4Block that owns the experts under this checkpoint prefix, or None."""
    kind, _, n = prefix.partition(".")
    if kind == "layers":
        blocks = getattr(stack, "blocks", None)
        li = int(n)
        return blocks[li] if (blocks is not None and li < len(blocks)) else None
    return getattr(stack, "mtp", None) if n == "0" else None


def _module_prefix(prefix: str) -> str:
    """Checkpoint block prefix -> module prefix ("layers.7" -> "blocks.7", "mtp.0" -> "mtp")."""
    kind, _, n = prefix.partition(".")
    return f"blocks.{n}" if kind == "layers" else "mtp"

MXFP4_BLOCK = 32
FP8_BLOCK = (128, 128)


# Storage format is decided by the weight's DTYPE, not its name.
#
# Name-matching got this wrong and the shape guard caught it: ROUTED experts are
# packed MXFP4 (I8, two e2m1 per byte, E8M0 block-32) but SHARED experts are
# block-FP8 (F8_E4M3, E8M0 block-128x128) -- same `ffn.`, same `w1/w2/w3`,
# different format. Measured from the checkpoint headers:
#
#   experts.0.w1        I8       [2048, 2048] -> [2048, 4096]  scale [2048, 128]
#   shared_experts.w1   F8_E4M3  [2048, 4096]                  scale [16, 32]
#
# The dtype says which is which unambiguously, so there is nothing to keep in
# sync with a naming convention that the checkpoint is free to change.
_PACKED_DTYPES = (torch.uint8, torch.int8)


def classify(dtype, has_scale: bool) -> str:
    """'mxfp4' (packed), 'fp8block', or 'dense', from the stored dtype."""
    if not has_scale:
        return "dense"
    if dtype in _PACKED_DTYPES:
        return "mxfp4"
    return "fp8block"


def _layer_of(key: str):
    if not key.startswith("layers."):
        return None
    try:
        return int(key.split(".", 2)[1])
    except (IndexError, ValueError):
        return None


class _Prefetch:
    """Reads checkpoint tensors ahead of the loader loop, in its order.

    ``order`` is the loop's read sequence as ``(shard, key)``. `get` returns
    the tensor for a key the readers were asked for (waiting if it is still in
    flight) and tops the queue back up to ``window`` reads ahead of it; a key
    the loop reads out of order is a miss (``None``) and the caller reads it
    itself. Each reader thread opens its own `safe_open` handles -- the
    handles are not shared across threads -- and `close` releases them all.
    With ``threads == 0`` or ``window == 0`` every `get` is a miss.
    """

    def __init__(self, order, shard_dir, threads: int, window: int):
        self.order, self.shard_dir = order, shard_dir
        self.window = int(window) if threads > 0 else 0
        self.pos = {k: i for i, k in enumerate(order)}
        self.cursor = 0                    # next entry of `order` to submit
        self.futures: dict = {}            # (shard, key) -> Future
        self.pool = None
        if self.window > 0 and order:
            import concurrent.futures as cf
            import threading
            self.pool = cf.ThreadPoolExecutor(max_workers=int(threads))
            self._local = threading.local()
            self._handles: list = []
            self._lock = threading.Lock()

    def _read(self, shard, key):
        from safetensors import safe_open
        files = getattr(self._local, "files", None)
        if files is None:
            files = self._local.files = {}
        if shard not in files:
            files[shard] = safe_open(os.path.join(self.shard_dir, shard),
                                     framework="pt", device="cpu")
            with self._lock:
                self._handles.append(files[shard])
        return files[shard].get_tensor(key)

    def _fill(self, upto: int):
        while self.cursor < len(self.order) and self.cursor < upto:
            e = self.order[self.cursor]
            if e not in self.futures:
                self.futures[e] = self.pool.submit(self._read, *e)
            self.cursor += 1

    def get(self, shard, key):
        if self.pool is None:
            return None
        e = (shard, key)
        i = self.pos.get(e)
        if i is None:
            return None
        # entries before `i` the loop never asked for: drop them
        for k in [k for k in self.futures if self.pos[k] < i]:
            self.futures.pop(k).cancel()
        if e not in self.futures:
            self.futures[e] = self.pool.submit(self._read, shard, key)
        self.cursor = max(self.cursor, i + 1)
        self._fill(i + 1 + self.window)
        return self.futures.pop(e).result()

    def close(self):
        if self.pool is None:
            return
        for f in self.futures.values():
            f.cancel()
        self.pool.shutdown(wait=True)
        for h in self._handles:
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass


def load_v4_weights(stack, index_path: str, shard_dir: str, *,
                    layers=None, device="cpu", dtype=torch.bfloat16,
                    verbose=False) -> dict:
    """Fill ``stack`` from a safetensors checkpoint. Returns a report.

    Args:
        stack: a ``V4LayerStack``.
        index_path: ``model.safetensors.index.json``.
        shard_dir: directory holding the shards named in the index.
        layers: iterable of layer indices to load, or None for all. Non-layer
            tensors (embed, norm, head, hc_head_*) are always loaded.

    Under expert parallelism this fills only the experts this rank owns. The
    shard geometry is read off each `V4MoE` (`ep_expert_offset` /
    `n_routed_local`), which is the same pair that sized its stacked buffers,
    so the loader cannot disagree with the model about what it holds. The
    report's ``ep_skipped_experts`` counts what was passed over; at world 1 it
    is 0 and every path here behaves exactly as it did before.
    """
    from safetensors import safe_open

    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]
    want_layers = None if layers is None else set(layers)

    # Group by base name so a weight and its scale are fetched together.
    # The MTP block loads when the stack was built with one; otherwise its
    # 1,575 tensors are skipped (counted by `mapping_report`, not silently).
    with_mtp = getattr(stack, "mtp", None) is not None
    bases: dict[str, dict[str, str]] = {}
    for k, shard in weight_map.items():
        if k.startswith("mtp.") and not with_mtp:
            continue
        base, _, leaf = k.rpartition(".")
        if leaf in ("weight", "scale"):
            bases.setdefault(base, {})[leaf] = shard
        else:
            bases.setdefault(k, {})["__bare__"] = shard

    sd = stack.state_dict()
    filled, skipped_layer, missing_target, errors = [], 0, [], []
    ep_skipped_experts = 0     # expert tensors belonging to another EP rank
    # WHICH experts arrived, per (layer, weight) -- not how many. A checkpoint
    # that names expert 7 twice and expert 9 never has the right count and the
    # wrong weights, so counting is not enough.
    # keyed by the MODULE prefix ("blocks.N" / "mtp") and the weight name
    slice_ids: dict[tuple, set] = __import__("collections").defaultdict(set)
    slice_expected: dict[str, int] = {}
    tp = getattr(stack, "tp", None)          # `V4TpShard` or None (world 1)
    open_files: dict[str, object] = {}

    def handle(shard):
        if shard not in open_files:
            open_files[shard] = safe_open(os.path.join(shard_dir, shard),
                                          framework="pt", device="cpu")
        return open_files[shard]

    def _mine(base, leaves) -> bool:
        """Will the loop below read this base? The same three skips it applies
        (layer filter, MTP, another EP rank's expert), so the prefetch reads
        exactly what the loop reads and nothing for another rank."""
        ckpt_key = base if "__bare__" in leaves else f"{base}.weight"
        li = _layer_of(ckpt_key)
        if want_layers is not None and li is not None and li not in want_layers:
            return False
        if skip_reason(ckpt_key, with_mtp) == "mtp":
            return False
        m_exp = _EXPERT_RE.match(ckpt_key)
        if m_exp is not None:
            ffn = getattr(_expert_owner(stack, m_exp.group(1)), 'ffn', None)
            off = int(getattr(ffn, 'ep_expert_offset', 0) or 0)
            n_local = getattr(ffn, 'n_routed_local', None)
            if n_local is not None and not (off <= int(m_exp.group(2)) < off + n_local):
                return False
        return True

    # READS AHEAD OF THE LOOP. The loop below is one thread doing, for each of
    # ~34k tensors, a page-faulting `get_tensor` from the checkpoint disk and
    # then a host->device copy; on the 2026-10-09 B300 benchmark node that was
    # 11.7 min for 169 GB (240 MB/s, a fraction of the disk and of the PCIe
    # link). `_Prefetch` keeps `TND_V4_LOAD_PREFETCH` tensors in flight on
    # `TND_V4_LOAD_THREADS` reader threads, in loop order, so the disk sees a
    # queue and the copy thread finds its bytes already in memory. 0 threads
    # restores the serial path byte for byte (the readers only READ).
    order = []
    for base, leaves in sorted(bases.items()):
        if not _mine(base, leaves):
            continue
        if "__bare__" in leaves:
            order.append((leaves["__bare__"], base))
        else:
            order.append((leaves["weight"], f"{base}.weight"))
            if "scale" in leaves:
                order.append((leaves["scale"], f"{base}.scale"))
    prefetch = _Prefetch(order, shard_dir,
                         threads=int(os.environ.get("TND_V4_LOAD_THREADS", "8") or 0),
                         window=int(os.environ.get("TND_V4_LOAD_PREFETCH", "64") or 0))

    def fetch(shard, key):
        t = prefetch.get(shard, key)
        return t if t is not None else handle(shard).get_tensor(key)

    try:
        for base, leaves in sorted(bases.items()):
            ckpt_key = base if "__bare__" in leaves else f"{base}.weight"
            li = _layer_of(ckpt_key)
            if want_layers is not None and li is not None and li not in want_layers:
                skipped_layer += 1
                continue
            if skip_reason(ckpt_key, with_mtp) == "mtp":
                continue
            # STACKED experts are handled BEFORE the target guard, because their
            # checkpoint key maps to `blocks.N.ffn.experts.M.wX.weight` and that
            # entry does not exist in stacked mode -- the guard would reject all 33k
            # expert tensors as having no target. This is the third time this guard
            # has run ahead of a storage form it did not know about.
            m_exp = _EXPERT_RE.match(ckpt_key)
            if m_exp is not None:
                owner, ei, which = m_exp.group(1), int(m_exp.group(2)), m_exp.group(3)
                blk = _expert_owner(stack, owner)
                ffn = getattr(blk, 'ffn', None)
                se = getattr(ffn, 'experts_stacked', None)
                # EXPERT PARALLELISM: this rank owns the global range
                # [off, off + n_local). The geometry is READ OFF THE MODULE --
                # `V4MoE` computed it from `ep_expert_shard` when it sized these
                # very buffers -- rather than passed in beside it. Two copies of
                # one shard rule is how a loader and a model come to disagree,
                # and a loader that disagrees with its model is exactly the
                # 137-GiB-of-uninitialised-experts failure this file's
                # `load_v4_weights_for_model` docstring records.
                #
                # At world 1 `off` is 0 and `n_local` is the full expert count,
                # so the test below is always true and nothing changes.
                off = int(getattr(ffn, 'ep_expert_offset', 0) or 0)
                n_local = getattr(ffn, 'n_routed_local', None)
                if n_local is not None and not (off <= ei < off + n_local):
                    # SKIPPED BEFORE THE TENSOR READ, not after: this is what
                    # makes rank r fetch 1/N of the checkpoint instead of all
                    # of it. `handle()` would open the shard and `get_tensor`
                    # would materialise the bytes.
                    ep_skipped_experts += 1
                    continue
                if se is not None and 'scale' in leaves:
                    mp = _module_prefix(owner)
                    wv = fetch(leaves['weight'], f'{base}.weight')
                    sv = fetch(leaves['scale'], f'{base}.scale')
                    # LOCAL slot index. `slice_ids` therefore accumulates local
                    # ids and the completeness check below -- which compares
                    # against `range(se.n_experts)` -- stays correct verbatim
                    # under a shard.
                    local = ei - off
                    se.assign(local, which, wv, sv)
                    filled.append(f'{mp}.ffn.experts_stacked[{local}].{which}')
                    slice_ids[(mp, which)].add(local)
                    slice_expected[mp] = se.n_experts
                    continue
            try:
                target = remap_v4_key(ckpt_key, with_mtp)
            except KeyError as e:
                errors.append(str(e))
                continue
            if target is not None and m_exp is not None:
                target = tp_local_expert_key(target, tp)   # per-expert ModuleList under TP
            # A PACKED target does not expose `.weight` at all -- its state_dict has
            # `.packed` and `.scale`. Checking `target in sd` before that is checked
            # rejects every expert tensor as 'no target' and leaves 66k entries at
            # their random init, which is what happened on the first full-depth load.
            packed_probe = (target[: -len('.weight')] + '.packed'
                            if target and target.endswith('.weight') else None)
            if target is None or (target not in sd
                                  and (packed_probe is None or packed_probe not in sd)):
                missing_target.append(ckpt_key)
                continue

            if "__bare__" in leaves:
                t = fetch(leaves["__bare__"], base)        # sliced once, below, with the dense path
            else:
                w = fetch(leaves["weight"], f"{base}.weight")
                kind = classify(w.dtype, "scale" in leaves)
                # A PACKED target keeps the checkpoint's own bytes: its
                # state_dict has `.packed` and `.scale` instead of `.weight`, so
                # both are written verbatim and nothing is expanded. This is the
                # 554 GiB -> 137 GiB difference, and it also makes the load
                # faster because there is no 4x expansion to write.
                packed_target = target[: -len(".weight")] + ".packed"
                if kind == "mxfp4" and packed_target in sd:
                    sc = fetch(leaves["scale"], f"{base}.scale")
                    for tgt, src in ((packed_target, w),
                                     (target[: -len(".weight")] + ".scale", sc)):
                        dst = sd[tgt]
                        if tuple(src.shape) != tuple(dst.shape):
                            errors.append(
                                f"{tgt}: checkpoint {tuple(src.shape)} vs model "
                                f"{tuple(dst.shape)}")
                            continue
                        dst.copy_(src.view(dst.dtype) if src.dtype != dst.dtype
                                  else src)
                        filled.append(tgt)
                    continue
                # An fp8 TARGET (`Fp8BlockLinear`) keeps the checkpoint's bytes
                # too: the e4m3 payload into `.weight`, the E8M0 grid into
                # `.scale`, nothing dequantised.
                scale_target = target[: -len(".weight")] + ".scale"
                # (The target holds the e4m3 payload as uint8 BYTES: a float8
                # buffer would be converted by the loader's `.to(dtype)`.)
                if (kind == "fp8block" and scale_target in sd
                        and sd[target].dtype == torch.uint8):
                    sc = fetch(leaves["scale"], f"{base}.scale")
                    w = tp_slice(w, target, tp)
                    sc = tp_slice(sc, scale_target, tp)
                    ok = True
                    for tgt, src in ((target, w), (scale_target, sc)):
                        dst = sd[tgt]
                        if tuple(src.shape) != tuple(dst.shape):
                            errors.append(
                                f"{tgt}: checkpoint {tuple(src.shape)} vs model "
                                f"{tuple(dst.shape)}")
                            ok = False
                            continue
                        dst.copy_(src.view(dst.dtype) if src.dtype != dst.dtype else src)
                    if ok:
                        filled.append(target)
                        filled.append(scale_target)
                    continue
                if kind == "dense":
                    t = w
                else:
                    sc = fetch(leaves["scale"], f"{base}.scale")
                    t = (dequant_mxfp4(w, sc, MXFP4_BLOCK, dtype) if kind == "mxfp4"
                         else dequant_fp8_block_e8m0(w, sc, FP8_BLOCK, dtype))

            t = tp_slice(t, target, tp)
            dst = sd[target]
            if tuple(t.shape) != tuple(dst.shape):
                errors.append(
                    f"{ckpt_key} -> {target}: checkpoint {tuple(t.shape)} vs "
                    f"model {tuple(dst.shape)}")
                continue
            dst.copy_(t.to(dst.dtype))
            filled.append(target)
            if verbose and len(filled) % 500 == 0:
                print(f"    filled {len(filled)}", flush=True)
    finally:
        prefetch.close()
        for f in open_files.values():
            try:
                f.__exit__(None, None, None)
            except Exception:
                pass

    stack.load_state_dict(sd, strict=False)
    # Stacked expert buffers are filled slice by slice through `assign`, so they
    # never appear in `filled` by key. Treat a stacked buffer as filled when its
    # layer received any expert slice; a layer that received NONE still shows up,
    # which is the case that matters.
    #
    # A STACKED BUFFER IS FILLED ONLY WHEN EVERY EXPERT SLICE ARRIVED.
    #
    # The previous rule was "the layer received ANY slice". That is 384x weaker
    # than the guard the per-expert path gets: per-expert storage puts
    # 256 experts x 3 weights x {packed, scale} = 1536 keys per layer through
    # `filled`, and every one is checked. Stacked storage has 4 buffers per
    # layer, so one arriving slice declared 256 experts loaded.
    #
    # That matters because the V4 path calls `to_empty()` before loading:
    # an expert that is never assigned holds UNINITIALISED memory, not zeros.
    # A model missing some fraction of its experts still produces fluent text
    # -- routing spreads over 256 of them -- it is just wrong, with nothing
    # anywhere reporting a problem. "0 unfilled" could not rule this out.
    #
    # Each buffer names the checkpoint weights it is built from, so a shortfall
    # can say which experts are missing rather than just that something is.
    _BUF_NEEDS = {"w13_packed": ("w1", "w3"), "w13_scale": ("w1", "w3"),
                  "w2_packed": ("w2",), "w2_scale": ("w2",)}
    filled_keys = set(filled)
    slice_gaps: list[str] = []
    for k in sd:
        if ".ffn.experts_stacked." not in k:
            continue
        layer = k.split(".ffn.")[0]                     # "blocks.N" or "mtp"
        buf = k.rsplit(".", 1)[1]
        need = _BUF_NEEDS.get(buf)
        expected = slice_expected.get(layer)
        if need is None or expected is None:
            continue                                    # no slices at all -> unfilled
        short = []
        for which in need:
            got = slice_ids.get((layer, which), set())
            if len(got) != expected:
                absent = sorted(set(range(expected)) - got)
                short.append(f"{which}: {len(got)}/{expected}"
                             f" (missing {absent[:6]}{'...' if len(absent) > 6 else ''})")
        if short:
            slice_gaps.append(f"{k} -- " + "; ".join(short))
        else:
            filled_keys.add(k)
    return {
        "filled": len(filled),
        "unfilled": sorted(set(sd) - filled_keys),
        "skipped_other_layers": skipped_layer,
        "ep_skipped_experts": ep_skipped_experts,
        "no_target": missing_target,
        "errors": errors,
        "expert_slice_gaps": slice_gaps,
    }


def is_v4_model(model) -> bool:
    """True for the V4 adapter or a bare V4 stack."""
    stack = getattr(model, "stack", model)
    return (hasattr(stack, "blocks") and hasattr(stack, "ratios")
            and hasattr(stack, "freqs_for"))


def resolve_snapshot_dir(model_name_or_path: str) -> str:
    """A local directory holding the shards, from a path OR a repo id.

    THE REPO ID IS THE COMMON CASE, and treating it as a path is not. A server
    is started with `--model deepseek-ai/DeepSeek-V4-Flash`, so
    `os.path.join(model_name_or_path, "model.safetensors.index.json")` builds
    the relative path `deepseek-ai/DeepSeek-V4-Flash/model.safetensors.index.json`,
    which exists nowhere. That cost a full 149 GiB stage and load: the weights
    were on disk, in the cache, and the loader could not see them.

    `snapshot_download(..., local_files_only=True)` resolves the cache without
    touching the network, so this works under HF_HUB_OFFLINE=1 -- which is how
    benchmark nodes run, and why a network fallback would be the wrong fix.
    """
    if os.path.isdir(model_name_or_path):
        return model_name_or_path
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(model_name_or_path, local_files_only=True)
    except Exception as exc:
        # A cache fetched with allow_patterns lacks README/LICENSE/.gitattributes,
        # and huggingface_hub >= 1.x then raises IncompleteSnapshotError; the
        # folder is still usable when it holds config.json and every shard.
        from tnd.model_loader import _cached_snapshot_folder, _missing_weights
        folder = _cached_snapshot_folder(model_name_or_path, None)
        if folder is not None and not _missing_weights(folder):
            return folder
        raise FileNotFoundError(
            f"{model_name_or_path!r} is neither a directory nor a cached "
            f"snapshot: {exc}. The V4 loader needs the shards on disk; stage "
            f"them first (scripts/bench-mirror-model.sh or "
            f"snapshot_download)."
        ) from None


def load_v4_weights_for_model(model, model_name_or_path: str, dtype,
                              device="cpu") -> dict:
    """Fill a V4 model from a checkpoint directory. Raises on an incomplete load.

    WHY `load_model` CANNOT DO THIS ITSELF. Its generic walk fills parameters by
    state_dict KEY. V4's routed-expert weights are SLICES of stacked packed
    buffers, written through the module, so a key-driven loader sees nothing to
    do and leaves 137 GiB of experts at zero. The server did exactly that and
    served empty completions: `Model loaded: 7,306,850,647 params, 13.61 GB`
    against the 151 GiB the model needs.

    A MoE with zeroed experts still RUNS -- logits come out, argmax picks a
    token, the loop ends on length -- so the failure is a well-formed response
    containing nothing, not an exception. That is why this refuses on any
    unfilled entry rather than warning.
    """
    stack = getattr(model, "stack", model)
    shard_dir = resolve_snapshot_dir(model_name_or_path)
    idx = os.path.join(shard_dir, "model.safetensors.index.json")
    if not os.path.isfile(idx):
        raise FileNotFoundError(
            f"no model.safetensors.index.json in {shard_dir} (from "
            f"{model_name_or_path!r}); the V4 loader walks the index to pair "
            f"each weight with its scale")
    rep = load_v4_weights(stack, idx, shard_dir, dtype=dtype)
    if rep["errors"] or rep["unfilled"]:
        # An unfilled STACKED buffer says "this layer's experts are incomplete"
        # but not which, so print the slice tally: it names the absent expert
        # ids directly, which is the difference between a diagnosable failure
        # and another node-hour spent finding out.
        gaps = rep.get("expert_slice_gaps") or []
        detail = (f" Expert slice gaps ({len(gaps)}): {gaps[:3]}." if gaps else "")
        raise RuntimeError(
            f"V4 weight load incomplete: {len(rep['unfilled'])} unfilled, "
            f"{len(rep['errors'])} errors. First unfilled: "
            f"{rep['unfilled'][:3]}. First error: {rep['errors'][:1]}.{detail} "
            f"Serving a partially-loaded MoE produces fluent nothing, so this "
            f"is fatal rather than a warning.")
    # TND_V4_FFN=auto (default) / mega: each layer's FFN half moves to the DeepGEMM mega
    # kernels' forms, the routed experts' TRT-LLM copy freed one layer at a time
    # (deepseek_v4_mega; auto keeps TND's kernels where the chain cannot run and says why).
    from tnd.models.deepseek_v4_mega import convert_stack
    rep["mega_layers"] = convert_stack(stack)
    return rep
