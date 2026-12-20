"""tnd._cuda_ops — one seam for the paged-CUDA ops (Phase 4 / 4d).

Every op presents the SAME signature as ``torch.ops.tnd_paged.<op>`` and routes to
one of two backends:

* **torch dispatcher** (default) — ``torch.ops.tnd_paged.<op>``, the torch-linked
  shims in ``csrc/torch_bindings.cpp``.
* **torch-free** (``TND_TORCHFREE_OPS=1``) — the DLPack module ``tnd._paged_cuda``
  (built in 4a; ``ldd`` shows zero libtorch). Torch tensors cross as
  ``tensor.__dlpack__()`` capsules; the current CUDA stream is passed as an int.

The torch-free kernels are OUT-PARAM (they never allocate): for the ops whose torch
shim allocated scratch internally (v2 / cascade / cascade_graph / block_table_to_csr)
this adapter allocates the identical tensors on the torch side and hands them across
as DLPack — so call sites are unchanged. Ops without a torch-free equivalent yet
(cutlass_linear_*, fp8_w8a8_linear, flashinfer_decode, the CUDAGraphBuffers class)
are NOT routed here and stay on ``torch.ops``/``torch.classes`` until 4b/4c.
"""
import math
import os

import torch

# Import the torch-free module if present (harmless in torch builds — just a dlopen).
_pc = None
try:
    from tnd import _paged_cuda as _pc  # packaged next to _paged_core
except Exception:  # pragma: no cover - import path fallback
    try:
        import _paged_cuda as _pc  # build-tree PYTHONPATH
    except Exception:
        _pc = None


def _torch_cuda_lib_present() -> bool:
    """True if the torch-linked libtnd_paged_cuda.so (the torch.ops dispatcher) is
    installed. Used to auto-select the backend when TND_TORCHFREE_OPS is unset."""
    d = os.path.dirname(os.path.abspath(__file__))
    for c in (os.path.join(d, "libtnd_paged_cuda.so"),
              os.path.join(d, "..", "libtnd_paged_cuda.so"),
              "/usr/lib/x86_64-linux-gnu/libtnd_paged_cuda.so",
              "/usr/lib/aarch64-linux-gnu/libtnd_paged_cuda.so",
              "/usr/local/lib/libtnd_paged_cuda.so", "/usr/lib/libtnd_paged_cuda.so"):
        if os.path.exists(c):
            return True
    try:
        import ctypes.util
        return ctypes.util.find_library("tnd_paged_cuda") is not None
    except Exception:
        return False


_env = os.environ.get("TND_TORCHFREE_OPS")
if _env is not None:
    _FLAG = _env == "1"                       # explicit override (A/B benching)
else:
    # Auto-select: torch-free ONLY in a torch-free bundle (_paged_cuda present AND
    # the torch dispatcher lib absent). A default torch build (both present) keeps
    # the torch.ops path until a full perf matrix flips the default — so this does
    # NOT change default behavior; it only makes the torch-free .deb turnkey.
    _FLAG = (_pc is not None) and (not _torch_cuda_lib_present())

_TORCHFREE = _FLAG and _pc is not None


def torchfree_enabled() -> bool:
    """True iff TND_TORCHFREE_OPS=1 AND tnd._paged_cuda actually loaded."""
    return _TORCHFREE


# Ops with a torch-free equivalent in tnd._paged_cuda (used by availability guards
# so they hold even when libtnd_paged_cuda.so — the torch dispatcher — is absent).
_COVERED = frozenset({
    "paged_attention_v1", "paged_attention_v2", "paged_attention_cascade",
    "paged_attention_cascade_graph", "reshape_and_cache", "reshape_and_cache_mla",
    "block_table_to_csr", "apply_grammar_penalty", "fused_greedy_sample",
    "fused_penalties", "fused_sample", "batched_sampling", "spec_verify",
    "rmsnorm", "fused_add_rmsnorm",
})


def available(op: str) -> bool:
    """True if `op` is usable — via the torch-free module (TND_TORCHFREE_OPS=1) or
    the torch dispatcher. Availability guards call this so the torch-free bundle
    doesn't need libtnd_paged_cuda.so registered."""
    if _TORCHFREE:
        return op in _COVERED
    try:
        return hasattr(torch.ops.tnd_paged, op)
    except Exception:
        return False


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def _dl(t):
    return t.__dlpack__()


def _dl_opt(t):
    return None if t is None else t.__dlpack__()


# ---- attention -------------------------------------------------------------
def paged_attention_v1(out, query, key_cache, value_cache, block_tables, seq_lens,
                       scale, block_size, k_scale=None, v_scale=None):
    if _TORCHFREE:
        _pc.paged_attention_v1(_dl(out), _dl(query), _dl(key_cache), _dl(value_cache),
                               _dl(block_tables), _dl(seq_lens), float(scale), int(block_size),
                               _stream(), _dl_opt(k_scale), _dl_opt(v_scale))
    else:
        torch.ops.tnd_paged.paged_attention_v1(out, query, key_cache, value_cache,
                                               block_tables, seq_lens, scale, block_size,
                                               k_scale, v_scale)


def paged_attention_v2(out, query, key_cache, value_cache, block_tables, seq_lens,
                       scale, block_size, max_seq_len):
    if _TORCHFREE:
        ns, nh, hs = query.shape[0], query.shape[1], query.shape[2]
        nparts = max(1, (int(max_seq_len) + 511) // 512)  # PARTITION_SIZE=512
        es = torch.empty(ns, nh, nparts, device=query.device, dtype=torch.float32)
        ml = torch.empty(ns, nh, nparts, device=query.device, dtype=torch.float32)
        to = torch.empty(ns, nh, nparts, hs, device=query.device, dtype=query.dtype)
        _pc.paged_attention_v2(_dl(out), _dl(es), _dl(ml), _dl(to), _dl(query),
                               _dl(key_cache), _dl(value_cache), _dl(block_tables),
                               _dl(seq_lens), float(scale), int(block_size),
                               int(max_seq_len), _stream())
    else:
        torch.ops.tnd_paged.paged_attention_v2(out, query, key_cache, value_cache,
                                               block_tables, seq_lens, scale, block_size,
                                               max_seq_len)


def _cascade_scratch(query, num_parts):
    ns, nh, hs = query.shape[0], query.shape[1], query.shape[2]
    es = torch.zeros(ns, nh, num_parts, device=query.device, dtype=torch.float32)
    ml = torch.full((ns, nh, num_parts), -math.inf, device=query.device, dtype=torch.float32)
    to = torch.zeros(ns, nh, num_parts, hs, device=query.device, dtype=query.dtype)
    return es, ml, to


def paged_attention_cascade(out, query, key_cache, value_cache, block_tables, seq_lens,
                            common_block_table, num_cascade_blocks, scale, block_size):
    if _TORCHFREE:
        # PARTITION_SIZE=512, block_size==16 (kernel constraint): parts = ceil(n/32)+1
        nparts = (int(num_cascade_blocks) + (512 // int(block_size)) - 1) // (512 // int(block_size)) + 1
        es, ml, to = _cascade_scratch(query, nparts)
        _pc.paged_attention_cascade(_dl(out), _dl(es), _dl(ml), _dl(to), _dl(query),
                                    _dl(key_cache), _dl(value_cache), _dl(block_tables),
                                    _dl(seq_lens), _dl(common_block_table),
                                    int(num_cascade_blocks), float(scale), int(block_size),
                                    _stream())
    else:
        torch.ops.tnd_paged.paged_attention_cascade(out, query, key_cache, value_cache,
                                                    block_tables, seq_lens, common_block_table,
                                                    num_cascade_blocks, scale, block_size)


def paged_attention_cascade_graph(out, query, key_cache, value_cache, block_tables, seq_lens,
                                  common_block_table, num_cascade_blocks_dev, max_cascade_blocks,
                                  scale, block_size):
    if _TORCHFREE:
        nparts = (int(max_cascade_blocks) + (512 // int(block_size)) - 1) // (512 // int(block_size)) + 1
        es, ml, to = _cascade_scratch(query, nparts)
        _pc.paged_attention_cascade_graph(_dl(out), _dl(es), _dl(ml), _dl(to), _dl(query),
                                          _dl(key_cache), _dl(value_cache), _dl(block_tables),
                                          _dl(seq_lens), _dl(common_block_table),
                                          _dl(num_cascade_blocks_dev), int(max_cascade_blocks),
                                          float(scale), int(block_size), _stream())
    else:
        torch.ops.tnd_paged.paged_attention_cascade_graph(out, query, key_cache, value_cache,
                                                          block_tables, seq_lens, common_block_table,
                                                          num_cascade_blocks_dev, max_cascade_blocks,
                                                          scale, block_size)


# ---- KV cache --------------------------------------------------------------
def reshape_and_cache(key, value, key_cache, value_cache, slot_mapping, k_scale=None, v_scale=None):
    if _TORCHFREE:
        _pc.reshape_and_cache(_dl(key), _dl(value), _dl(key_cache), _dl(value_cache),
                              _dl(slot_mapping), _stream(), _dl_opt(k_scale), _dl_opt(v_scale))
    else:
        torch.ops.tnd_paged.reshape_and_cache(key, value, key_cache, value_cache,
                                              slot_mapping, k_scale, v_scale)


def reshape_and_cache_mla(latent, latent_cache, slot_mapping):
    if _TORCHFREE:
        _pc.reshape_and_cache_mla(_dl(latent), _dl(latent_cache), _dl(slot_mapping), _stream())
    else:
        torch.ops.tnd_paged.reshape_and_cache_mla(latent, latent_cache, slot_mapping)


def block_table_to_csr(block_table, seq_lens, page_size):
    if _TORCHFREE:
        ns, mbps = block_table.shape[0], block_table.shape[1]
        indptr = torch.empty(ns + 1, device=block_table.device, dtype=torch.int32)
        indices = torch.empty(ns * mbps, device=block_table.device, dtype=torch.int32)
        last = torch.empty(ns, device=block_table.device, dtype=torch.int32)
        _pc.block_table_to_csr(_dl(block_table), _dl(seq_lens), _dl(indptr), _dl(indices),
                               _dl(last), int(page_size), _stream())
        return indptr, indices, last
    return torch.ops.tnd_paged.block_table_to_csr(block_table, seq_lens, page_size)


# ---- sampling --------------------------------------------------------------
def apply_grammar_penalty(logits, bitmasks):
    if _TORCHFREE:
        _pc.apply_grammar_penalty(_dl(logits), _dl(bitmasks), _stream())
    else:
        torch.ops.tnd_paged.apply_grammar_penalty(logits, bitmasks)


def fused_greedy_sample(logits, bitmasks, eos_ids, next_tokens, finished):
    if _TORCHFREE:
        _pc.fused_greedy_sample(_dl(logits), _dl(bitmasks), _dl(eos_ids),
                                _dl(next_tokens), _dl(finished), _stream())
    else:
        torch.ops.tnd_paged.fused_greedy_sample(logits, bitmasks, eos_ids, next_tokens, finished)


def fused_sample(logits, bitmasks, temperatures, top_ks, top_ps, min_ps,
                 seeds, offsets, eos_ids, next_tokens, finished):
    if _TORCHFREE:
        _pc.fused_sample(_dl(logits), _dl(bitmasks), _dl(temperatures),
                         _dl(top_ks), _dl(top_ps), _dl(min_ps), _dl(seeds),
                         _dl(offsets), _dl(eos_ids), _dl(next_tokens),
                         _dl(finished), _stream())
    else:
        torch.ops.tnd_paged.fused_sample(logits, bitmasks, temperatures, top_ks,
                                         top_ps, min_ps, seeds, offsets, eos_ids,
                                         next_tokens, finished)


def spec_verify(logits, logit_offsets, draft_tokens, spec_k, temperatures,
                top_ks, top_ps, min_ps, seeds, offsets, ignore_eos, eos_ids,
                packed_out):
    if _TORCHFREE:
        _pc.spec_verify(_dl(logits), _dl(logit_offsets), _dl(draft_tokens),
                        _dl(spec_k), _dl(temperatures), _dl(top_ks),
                        _dl(top_ps), _dl(min_ps), _dl(seeds), _dl(offsets),
                        _dl(ignore_eos), _dl(eos_ids), _dl(packed_out),
                        _stream())
    else:
        torch.ops.tnd_paged.spec_verify(logits, logit_offsets, draft_tokens,
                                        spec_k, temperatures, top_ks, top_ps,
                                        min_ps, seeds, offsets, ignore_eos,
                                        eos_ids, packed_out)


def fused_penalties(logits, output_tokens, output_lens, rep_penalties, freq_penalties, pres_penalties):
    if _TORCHFREE:
        _pc.fused_penalties(_dl(logits), _dl(output_tokens), _dl(output_lens),
                            _dl(rep_penalties), _dl(freq_penalties), _dl(pres_penalties), _stream())
    else:
        torch.ops.tnd_paged.fused_penalties(logits, output_tokens, output_lens,
                                            rep_penalties, freq_penalties, pres_penalties)


# ---- norm (csrc/norm/rmsnorm.cu) -------------------------------------------
def rmsnorm(x, weight, eps):
    """``rmsnorm(x) * weight`` in ``weight``'s dtype. ``x`` is contiguous
    ``[..., hidden]``, ``weight`` is contiguous ``[hidden]``."""
    if _TORCHFREE:
        y = torch.empty(x.shape, dtype=weight.dtype, device=x.device)
        _pc.rmsnorm(_dl(x), _dl(weight), _dl(y), float(eps), _stream())
        return y
    return torch.ops.tnd_paged.rmsnorm(x, weight, float(eps))


def fused_add_rmsnorm(x, residual, weight, eps):
    """``(out, new_residual)`` with ``new_residual = x + residual`` and
    ``out = rmsnorm(new_residual) * weight``, both in ``x``'s dtype. ``x`` and
    ``residual`` are contiguous and share shape and dtype."""
    if _TORCHFREE:
        out = torch.empty_like(x)
        new_residual = torch.empty_like(x)
        _pc.fused_add_rmsnorm(_dl(x), _dl(residual), _dl(weight), _dl(out),
                              _dl(new_residual), float(eps), _stream())
        return out, new_residual
    out, new_residual = torch.ops.tnd_paged.fused_add_rmsnorm(
        x, residual, weight, float(eps))
    return out, new_residual


# ---- CUDA graph buffers (Phase 4 / 4c) -------------------------------------
class _TorchFreeGraphBuffers:
    """Wraps the torch-free ``tnd._paged_cuda.CUDAGraphBuffers`` so it presents the
    EXACT ``torch.classes.tnd_paged.CUDAGraphBuffers`` interface: getters return
    writable borrowed torch tensors (``torch.from_dlpack`` of the exported device
    buffer), and populate/populate_cascade/zero pass host int32 pointers + the
    current CUDA stream. Getters are called once (cached by the runner)."""

    def __init__(self, impl):
        self._b = impl

    def token_ids(self): return torch.from_dlpack(self._b.token_ids())
    def positions(self): return torch.from_dlpack(self._b.positions())
    def slot_mapping(self): return torch.from_dlpack(self._b.slot_mapping())
    def block_table(self): return torch.from_dlpack(self._b.block_table())
    def seq_lens(self): return torch.from_dlpack(self._b.seq_lens())
    def query_start_loc(self): return torch.from_dlpack(self._b.query_start_loc())
    def sample_indices(self): return torch.from_dlpack(self._b.sample_indices())
    def logit_bitmasks(self): return torch.from_dlpack(self._b.logit_bitmasks())
    def num_cascade_blocks(self): return torch.from_dlpack(self._b.num_cascade_blocks())
    def common_block_table(self): return torch.from_dlpack(self._b.common_block_table())
    def max_batch_size(self): return self._b.max_batch_size()
    def max_blocks_per_seq(self): return self._b.max_blocks_per_seq()
    def block_size(self): return self._b.block_size()
    def vocab_size(self): return self._b.vocab_size()

    def populate(self, token_ids, positions, slot_mapping, block_table, seq_lens,
                 query_start_loc, sample_indices, logit_bitmasks, num_reqs, bt_cols=-1):
        self._b.populate(token_ids.data_ptr(), positions.data_ptr(), slot_mapping.data_ptr(),
                         block_table.data_ptr(), seq_lens.data_ptr(), query_start_loc.data_ptr(),
                         sample_indices.data_ptr(),
                         logit_bitmasks.data_ptr() if logit_bitmasks is not None else 0,
                         int(num_reqs), _stream())
        # `bt_cols` is accepted for the torch class's signature and not forwarded: the torch-free
        # pybind `populate` always copies every column, which is correct for any caller.

    def populate_cascade(self, common_bt, ncb):
        self._b.populate_cascade(common_bt.data_ptr(), int(ncb), _stream())

    def zero(self):
        self._b.zero(_stream())


def graph_buffers_available() -> bool:
    if _TORCHFREE:
        return hasattr(_pc, "CUDAGraphBuffers")
    try:
        return hasattr(torch.classes.tnd_paged, "CUDAGraphBuffers")
    except Exception:
        return False


def make_graph_buffers(max_batch_size, max_blocks_per_seq, block_size, vocab_size):
    """CUDAGraphBuffers factory — torch-free pybind class (wrapped) under
    TND_TORCHFREE_OPS=1, else the torch custom class. Same interface either way."""
    if _TORCHFREE:
        return _TorchFreeGraphBuffers(
            _pc.CUDAGraphBuffers(int(max_batch_size), int(max_blocks_per_seq),
                                 int(block_size), int(vocab_size)))
    return torch.classes.tnd_paged.CUDAGraphBuffers(
        max_batch_size, max_blocks_per_seq, block_size, vocab_size)
