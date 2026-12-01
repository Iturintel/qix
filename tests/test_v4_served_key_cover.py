"""The EP serve warm's Triton compile keys cover the served steps' keys (CPU).

A benchmark run on 2026-11-24 (4x B300, DeepSeek-V4-Flash, EP4): after the serve warm (28
steps, prompt rows 16,384, walk to position 245,760), served step 3193 compiled
`_compressor_feed_kernel` three times (one per compressor lane, 21.3-21.5 s) on ranks 0, 2
and 3, and rank 1 compiled `_mx4_pack_kernel`, `_index_score_gather_kernel` and
`_combine_prefix_kernel` (disk-cache hits). The logged keys (`SERVED`, copied from the log)
show what differed from what the warm compiled:

* `_compressor_feed_kernel`: every argument Triton specialises was 16-divisible except
  ``len_ptr``. A ragged step packs its segment table end to end (`RaggedStep`): ``len`` sat
  8 * N bytes in, aligned only for an even segment count N. The warm's feeds were aligned
  (a chunk's `feed_segments` allocates its own start and length), so an odd N compiled anew.
* the other three: the step's counts (``R``, ``Kc`` and the strides equal to it, ``K2``,
  ``off2``) fell in another ``== 1`` / ``% 16`` class than the warm's.

Triton keys a compile on each argument that is not a constexpr
(triton/runtime/jit.py `create_specialize_impl`, triton/backends/compiler.py
`get_arg_specialization`): an int on ``== 1`` and ``% 16 == 0``, a pointer on
``data_ptr() % 16 == 0``, an argument named in ``do_not_specialize`` on neither. `_key`
models that rule; each kernel's parameters and ``do_not_specialize`` are read from its
source, so the test runs without Triton. The step's pointers are real tensors built on the
CPU by the code the served step runs (`RaggedStep`, `feed_segments`, `_segment_args`).
"""
from __future__ import annotations

import ast
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

import torch  # noqa: E402

from tnd.kernels import v4_compress_prefill as cp  # noqa: E402
from tnd.models.deepseek_v4_attention import RaggedStep  # noqa: E402

_KERNELS = os.path.join(_HERE, "..", "python", "tnd", "kernels")

# The four kernels the run compiled inside served steps.
_FILES = {
    "_compressor_feed_kernel": "v4_compress_prefill.py",
    "_mx4_pack_kernel": "v4_index_score_tc.py",
    "_index_score_gather_kernel": "v4_index_score.py",
    "_combine_prefix_kernel": "v4_flashmla_prefill.py",
}

# The served keys, as the log printed them (typed arguments; the 16-divisible ones).
SERVED = {
    "_compressor_feed_kernel": (
        "m_ptr: *fp32, l_ptr: *fp32, acc_ptr: *fp32, ent_ptr: *bf16, keyed_ptr: *u8, "
        "kv_ptr: *bf16, sc_ptr: *bf16, ape_ptr: *fp32, nw_ptr: *bf16, freqs_ptr: *fp32, "
        "start_ptr: *i64, len_ptr: *i64, bt_ptr: *i64, ring_ptr: *i64, n_seg: i32, "
        "base_m: i64, base_e: i64, n_bt_cols: i32, block_size: i32, stride_kvs: i32, "
        "stride_ape: i32, stride_mb: i32, stride_mr: i32, stride_eb: i32, stride_eo: i32, "
        "stride_bt: i32, mx_ptr: *bf16, base_x: i64, stride_xb: i32",
        "m_ptr, l_ptr, acc_ptr, ent_ptr, keyed_ptr, kv_ptr, sc_ptr, ape_ptr, nw_ptr, "
        "freqs_ptr, start_ptr, bt_ptr, ring_ptr, base_m, base_e, block_size, stride_kvs, "
        "stride_ape, stride_mb, stride_mr, stride_eb, stride_eo, mx_ptr, base_x, stride_xb"),
    "_mx4_pack_kernel": (
        "x_ptr: *bf16, code_ptr: *u8, scale_ptr: *u8, R: i32, stride_x: i32, stride_c: i32, "
        "stride_s: i32",
        "x_ptr, code_ptr, scale_ptr, stride_x, stride_c"),
    "_index_score_gather_kernel": (
        "q_ptr: *bf16, e_ptr: *bf16, ids_ptr: *i64, hw_ptr: *fp32, out_ptr: *fp32, "
        "valid_ptr: *i64, Kc: i32, stride_qb: i32, stride_qh: i32, stride_en: i32, "
        "stride_ib: i32, stride_hb: i32, stride_ob: i32, stride_vb: i32",
        "q_ptr, e_ptr, ids_ptr, hw_ptr, out_ptr, valid_ptr, stride_qb, stride_qh, stride_en, "
        "stride_hb"),
    "_combine_prefix_kernel": (
        "i1_ptr: *i64, stride_i1: i32, K1: i32, nv_ptr: *i64, roff_ptr: *i64, K2: i32, "
        "off2: i32, idx_ptr: *i32, len_ptr: *i32, W: i32",
        "i1_ptr, stride_i1, K1, nv_ptr, roff_ptr, idx_ptr, len_ptr, W"),
}

# Arguments whose value is the same on every step of one model on one pool: set from a
# constexpr of the same key (``stride_s = D // 32``) or from a tensor that lives as long as
# the model or the pool (arenas, parameters, the rope table, layer offsets). The warm runs
# every layer of every lane, so it launches them with these very values.
STEP_CONSTANT = {
    "_compressor_feed_kernel": {"m_ptr", "l_ptr", "acc_ptr", "ent_ptr", "keyed_ptr", "ape_ptr",
                                "nw_ptr", "freqs_ptr", "base_m", "base_e", "block_size",
                                "stride_kvs", "stride_ape", "stride_mb", "stride_mr",
                                "stride_eb", "stride_eo", "mx_ptr", "base_x", "stride_xb"},
    "_mx4_pack_kernel": {"stride_x", "stride_c", "stride_s"},
    "_index_score_gather_kernel": {"e_ptr", "stride_qh", "stride_en", "stride_qb",
                                   "stride_hb"},
    "_combine_prefix_kernel": {"stride_i1", "K1", "W"},
}
# Arguments that change with the step but are aligned by construction: a tensor allocated
# for the step (the allocator returns 512-byte-aligned blocks on CUDA), or a view at a
# 16-byte multiple of one (``kv`` / ``score`` are column slices 2 * coff * W bytes apart).
STEP_FRESH = {
    "_compressor_feed_kernel": {"kv_ptr", "sc_ptr"},
    "_mx4_pack_kernel": {"x_ptr", "code_ptr", "scale_ptr"},
    "_index_score_gather_kernel": {"q_ptr", "hw_ptr", "out_ptr"},
    "_combine_prefix_kernel": {"i1_ptr", "idx_ptr", "len_ptr"},
}


def _kernel(name: str):
    """``(params in order, constexpr names, do_not_specialize)`` of a ``@triton.jit``
    kernel, read from its source."""
    tree = ast.parse(open(os.path.join(_KERNELS, _FILES[name])).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            params = [a.arg for a in args]
            const = {a.arg for a in args
                     if a.annotation is not None and "constexpr" in ast.unparse(a.annotation)}
            dns: set = set()
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and "jit" in ast.unparse(d.func):
                    for kw in d.keywords:
                        if kw.arg == "do_not_specialize":
                            dns |= {ast.literal_eval(e) for e in kw.value.elts}
            return params, const, dns
    raise AssertionError(f"{name} not found in {_FILES[name]} (renamed? update this test)")


def _key(name: str, args: dict) -> tuple:
    """Triton's specialisation of ``args`` (name -> int or tensor) for kernel ``name``."""
    params, _, dns = _kernel(name)
    out = []
    for p in params:
        if p not in args:
            continue
        v = args[p]
        if p in dns:
            cls = None
        elif isinstance(v, int):
            cls = "1" if v == 1 else "D" if v % 16 == 0 else ""
        else:
            cls = "D" if v.data_ptr() % 16 == 0 else ""
        out.append((p, cls))
    return tuple(out)


def _served(name: str):
    typed, div16 = SERVED[name]
    names = [part.split(":")[0].strip() for part in typed.split(",")]
    return names, {d.strip() for d in div16.split(",")}


def test_every_served_key_differs_only_in_arguments_no_longer_specialised():
    """The served keys from the log: each argument Triton specialised that was NOT
    16-divisible must now be unspecialised (or set by the model and the pool alone, the same
    on every step). Fails on the old kernels: ``len_ptr``, ``R``, ``Kc`` and its strides,
    ``K2`` and ``off2`` were specialised."""
    for name in SERVED:
        params, const, dns = _kernel(name)
        names, div16 = _served(name)
        assert [p for p in params if p not in const and p in names] == names, name
        odd = {p for p in names if p not in div16 and p not in dns}
        assert odd <= STEP_CONSTANT[name], (
            f"{name}: {sorted(odd - STEP_CONSTANT[name])} change with the step and are "
            f"still specialised")


def test_every_argument_that_moves_with_the_step_is_unspecialised_or_fresh():
    """Every argument either stays with the model and pool, is allocated for the step, or
    is left out of the key: nothing a step's rows, segments or positions decide can open a
    new variant."""
    for name in SERVED:
        params, const, dns = _kernel(name)
        names, _ = _served(name)
        # Triton ignores a name that is not a parameter: a typo would specialise silently.
        assert dns <= set(params) - const, f"{name}: {sorted(dns - set(params))} unknown"
        free = set(names) - STEP_CONSTANT[name] - STEP_FRESH[name]
        assert free <= dns, f"{name}: {sorted(free - dns)} move with the step"


def _feed_args(bt: torch.Tensor, starts, lens) -> dict:
    """The step-dependent arguments of a `compressor_feed` launch, built by the code the
    launch runs (`_segment_args`, the contiguity checks)."""
    bt, starts, lens = cp._segment_args(bt, starts, lens)
    if bt.stride(1) != 1:
        bt = bt.contiguous()
    if not starts.is_contiguous():
        starts = starts.contiguous()
    if not lens.is_contiguous():
        lens = lens.contiguous()
    return {"start_ptr": starts, "len_ptr": lens, "bt_ptr": bt, "ring_ptr": bt,
            "n_seg": int(bt.shape[0]), "n_bt_cols": int(bt.shape[1]),
            "stride_bt": int(bt.stride(0))}


_BLOCK = 256          # V4-Flash's KV block (tokens)
_COLS = 961           # block-table columns: 245,760 / 256 + 1 (an odd width, as served)


def _ragged(seg_lens, starts) -> RaggedStep:
    segs, lo = [], 0
    for s, p in zip(seg_lens, starts):
        segs.append((lo, lo + s, p))
        lo += s
    pos = torch.cat([torch.arange(p, p + s) for s, p in zip(seg_lens, starts)])
    rows = torch.zeros(len(segs), _COLS, dtype=torch.int32)
    return RaggedStep(segs, pos, rows)


def _warm_feed_keys() -> set:
    """The feed launches of the serve warm's step classes: a prompt chunk of 16,384 rows from
    each walk position (`feed_segments`, one segment), and a ragged step of decode rows
    beside a chunk (two segments)."""
    keys = set()
    table = torch.zeros(4, _COLS, dtype=torch.int64)
    for p in range(0, 245_760 + 1, 16_384):
        st, ln = cp.feed_segments(p, 16_384, table[0])
        keys.add(_key("_compressor_feed_kernel", _feed_args(table[0], st, ln)))
    rg = _ragged([1, 16_384], [3, 16_384])
    keys.add(_key("_compressor_feed_kernel", _feed_args(rg.bt, rg.start, rg.len)))
    return keys


def test_the_warm_feed_keys_cover_every_served_ragged_and_chunk_step():
    """The case the change makes true: served steps of 1 to 9 segments (odd and even, the
    log's step had an odd count), prompts and decode rows at positions up to 245,760, and
    chunks read from any block-table row, all launch a key the warm launched. Fails on the
    old code: an odd segment count left ``len_ptr`` 8 bytes off a 16-byte boundary."""
    warm = _warm_feed_keys()
    table = torch.zeros(9, _COLS, dtype=torch.int64)
    served = set()
    for n in range(1, 10):
        lens = [16_384 - 1_000 * (n - 1)] + [1] * (n - 1)          # a chunk + decode rows
        starts = [65_536 + 17] + [100_000 + 31 * i for i in range(n - 1)]
        rg = _ragged(lens, starts)
        served.add(_key("_compressor_feed_kernel", _feed_args(rg.bt, rg.start, rg.len)))
    for row in range(9):                  # a chunk reading block-table row `row` (a view)
        st, ln = cp.feed_segments(229_376, 16_384, table[row])
        served.add(_key("_compressor_feed_kernel", _feed_args(table[row], st, ln)))
    assert served <= warm, f"served keys the warm never launched: {served - warm}"


def test_a_ragged_step_starts_each_list_on_16_bytes():
    """Boundary: the one-segment and the odd-segment tables. Every list of the segment table
    starts 16-byte aligned, whatever N; the values are unchanged."""
    for n in (1, 2, 3, 7):
        rg = _ragged([5] + [1] * (n - 1), [10] + [40 + i for i in range(n - 1)])
        for t in (rg.lo, rg.len, rg.start):
            assert t.data_ptr() % 16 == 0, (n, t)
        if rg.dec_rows is not None:
            assert rg.dec_rows.data_ptr() % 16 == 0
            assert rg.dec_rows.tolist() == [5 + i for i in range(n - 1)]
        assert rg.len.tolist() == [5] + [1] * (n - 1)
        assert rg.start.tolist() == [10] + [40 + i for i in range(n - 1)]
        assert rg.lo.tolist() == [0] + [5 + i for i in range(n - 1)]


@pytest.mark.parametrize("name,arg,values", [
    ("_mx4_pack_kernel", "R", (1, 7, 16, 16_384, 16_391)),
    ("_index_score_gather_kernel", "Kc", (1, 61, 64, 4_096, 4_099)),
    ("_index_score_gather_kernel", "stride_ib", (1, 61, 64, 4_096, 4_099)),
    ("_combine_prefix_kernel", "K2", (1, 33, 512, 61_440)),
    ("_combine_prefix_kernel", "off2", (0, 1, 7, 8_192, 61_441)),
])
def test_a_step_count_opens_no_new_variant(name, arg, values):
    """The counts of rows, entries and offsets a step brings fall in one key whatever their
    value (the log's served values were not 16-divisible; the warm's were)."""
    assert len({_key(name, {arg: v}) for v in values}) == 1, (name, arg)


# ---- the 099c3bd64 residue -------------------------------------------------------------------
#
# 4x B300, V4-Flash, EP4, tree 099c3bd64 (2026-11-24, after a warm start; read from the rank
# server logs): with the fix above in, the measured
# cells still compiled 82 Triton variants inside served steps (3.44 s), the bench warm-up 121
# more. `RESIDUE` holds every distinct key the log printed, per kernel: (the constexprs, the
# arguments Triton specialised as 16-divisible). An int argument equal to 1 shows among the
# constexprs (``tiles_per_split=1``). The warp count is not in the line.
#
# Two causes. An argument that moves with the step was specialised (its ``== 1`` / ``% 16``
# class, a pointer's alignment): `RESIDUE_STEP_ARGS`, now unspecialised in each kernel. A
# compile-time constant follows the step's shape or route (a top-k's ``BLOCK``, the index
# table's ``BLOCK2``, the argmax ``CH``, a code path): `tnd.kernels.v4_variant_warm` compiles
# each bucket before the server is ready.

_FILES.update({
    "_score_tc_kernel": "v4_index_score_tc.py",
    "_score_decode_tc_kernel": "v4_index_score_tc.py",
    "_topk_entries_kernel": "v4_index_score.py",
    "_topk_flat_kernel": "v4_index_score.py",
    "_table_kernel": "v4_fi_sparse_decode.py",
    "_gather_ws_kernel": "v4_flashmla_prefill.py",
    "_combine_kernel": "v4_flashmla_prefill.py",
    "_argmax_part_kernel": "argmax_rows.py",
    "_argmax_join_kernel": "argmax_rows.py",
    "_heads_rope_fp8_dg_tiled_kernel": "v4_decode_fused.py",
    "_heads_rope_fp8_dg_kernel": "v4_decode_fused.py",
    "_hc_post_pre_kernel": "v4_mhc_fused.py",
    "_hc_reduce_norm_kernel": "v4_mhc_fused.py",
    "_hc_post_pre_tiled_kernel": "v4_mhc_fused.py",
    "_hc_reduce_norm_tiled_kernel": "v4_mhc_fused.py",
})

_TE = "HAS_VALID=False, HAS_FLAT={f}, HAS_NV=True, KEEP_POS_INF=False, CAND=False, PART={b}, BLOCK={b}, LOW=0"
_TE_D = ("score_ptr, valid_ptr, flat_ptr, out_ptr, ent_ptr, {kc}k, offset, {sb}stride_vb, stride_vk, "
         "{sf}stride_ob, stride_eb, cand_ptr, stride_cb, part0{nv}")


def _te(b, kc, nv, flat=False):
    cx = ("stride_f=1, " if flat else "") + _TE.format(f=flat, b=b)
    return cx, _TE_D.format(kc="Kc, " if kc else "", sb="stride_sb, " if kc else "",
                            sf="" if flat else "stride_f, ", nv=", nv_ptr" if nv else "")


_SC = "ratio=1, H=64, D=128, BN=128, VIS=1, HAVE_LEN=False, MX4=False"


def _sc(div, one=False):
    cx = _SC.replace("ratio=1, ", "ratio=1, tiles_per_split=1, ") if one else _SC
    return cx, "qs_ptr, qs_stride, ks_ptr, w_ptr, " + div


RESIDUE = {
    "_score_tc_kernel": [_sc(d) for d in (
        "len_ptr, out_ptr, Kc, kc_rows, q_offset, stride_wt, stride_ot",
        "len_ptr, out_ptr, Kc, kc_rows, q_offset, tiles_per_split, stride_wt, stride_ot",
        "len_ptr, out_ptr, S, Kc, kc_rows, q_offset, stride_wt, stride_ot",
        "len_ptr, out_ptr, S, kc_rows, q_offset, stride_wt",
        "len_ptr, out_ptr, S, kc_rows, q_offset, tiles_per_split, stride_wt",
        "len_ptr, out_ptr, kc_rows, q_offset, stride_wt",
        "len_ptr, out_ptr, kc_rows, q_offset, tiles_per_split, stride_wt",
        "nv_ptr, len_ptr, out_ptr, Kc, kc_rows, q_offset, stride_wt, stride_ot",
        "nv_ptr, len_ptr, out_ptr, Kc, kc_rows, q_offset, tiles_per_split, stride_wt, stride_ot",
        "nv_ptr, len_ptr, out_ptr, S, kc_rows, q_offset, stride_wt",
        "nv_ptr, len_ptr, out_ptr, S, kc_rows, q_offset, tiles_per_split, stride_wt",
        "nv_ptr, len_ptr, out_ptr, kc_rows, q_offset, stride_wt",
        "nv_ptr, len_ptr, out_ptr, kc_rows, q_offset, tiles_per_split, stride_wt")]
    + [_sc("len_ptr, out_ptr, kc_rows, q_offset, stride_wt", one=True),
       _sc("nv_ptr, len_ptr, out_ptr, kc_rows, q_offset, stride_wt", one=True)],
    "_topk_entries_kernel": [_te(b, kc, nv) for b in (1024, 2048, 4096)
                             for kc in (True, False) for nv in (True, False)]
    + [_te(1024, False, True, flat=True), _te(2048, False, True, flat=True)],
    "_table_kernel": [
        ("W=128, HAS2=True, BLOCK2=2048, PDL=True",
         "w_ptr, e_ptr, tab_ptr, lens_ptr, sl_ptr, K2, stride_w, stride_e, stride_t"),
        ("W=128, HAS2=True, BLOCK2=2048, PDL=True", "w_ptr, e_ptr, tab_ptr, lens_ptr, sl_ptr, stride_w"),
        ("W=128, HAS2=True, BLOCK2=2048, PDL=True",
         "w_ptr, e_ptr, tab_ptr, lens_ptr, sl_ptr, stride_w, stride_t"),
        ("W=128, HAS2=True, BLOCK2=512, PDL=True", "w_ptr, e_ptr, tab_ptr, lens_ptr, sl_ptr, stride_w"),
    ],
    "_topk_flat_kernel": [
        ("RATIO=4, BLOCK_SIZE=128, EPB=32, BLOCK=1024", "key_ptr, bt_ptr, out_ptr, k, stride_ob"),
        ("RATIO=4, BLOCK_SIZE=128, EPB=32, BLOCK=512", "key_ptr, bt_ptr, out_ptr"),
        ("RATIO=4, BLOCK_SIZE=128, EPB=32, BLOCK=8192", "key_ptr, bt_ptr, out_ptr, k, stride_ob"),
    ],
    "_score_decode_tc_kernel": [
        ("H=64, D=128, BN=128, NB=2, KEY=False, PDL=True", "ids_ptr, nv_ptr, w_ptr, out_ptr, stride_wb"),
        ("H=64, D=128, BN=128, NB=2, KEY=True, PDL=True", "ids_ptr, nv_ptr, w_ptr, out_ptr, stride_wb"),
    ],
    "_argmax_part_kernel": [
        ("CH=4096, BLOCK=1024", "x_ptr, pv_ptr, pi_ptr, pn_ptr, NP"),
        ("CH=8192, BLOCK=1024", "x_ptr, pv_ptr, pi_ptr, pn_ptr, NP"),
        ("CH=16384, BLOCK=1024", "x_ptr, pv_ptr, pi_ptr, pn_ptr"),
        ("CH=32768, BLOCK=1024", "x_ptr, pv_ptr, pi_ptr, pn_ptr"),
        ("CH=65536, BLOCK=1024", "x_ptr, pv_ptr, pi_ptr, pn_ptr"),
    ],
    "_argmax_join_kernel": [
        ("NP2=32", "pv_ptr, pi_ptr, pn_ptr, out_ptr, NP"),
        ("NP2=16", "pv_ptr, pi_ptr, pn_ptr, out_ptr, NP"),
        ("NP2=8", "pv_ptr, pi_ptr, pn_ptr, out_ptr"),
        ("NP2=4", "pv_ptr, pi_ptr, pn_ptr, out_ptr"),
        ("NP2=2", "pv_ptr, pi_ptr, pn_ptr, out_ptr"),
    ],
    "_index_score_gather_kernel": [
        ("H=64, HP=64, D=128, BLOCK_K=64, KEY=False, ROUND=False, MASK=False, MX4=False, EPB=1, "
         "OPAQUE=True", "q_ptr, e_ptr, hw_ptr, out_ptr, stride_qb, stride_qh, stride_en, stride_hb"),
    ],
    "_gather_ws_kernel": [
        ("D=512, FP8_1=False, RD=0, SB=64, HAS2=False, PAGE2=0, RD2=0, SB2=64, ROWB2=1, SROW2=8",
         "ws_ptr, stride_ws, t1_ptr, stride_t1, r1_ptr, n1, s1_ptr, stride_s1, rp_ptr, stride_rp, "
         "t2_ptr, stride_t2, r2_ptr"),
        ("D=512, FP8_1=False, RD=0, SB=64, HAS2=True, PAGE2=0, RD2=0, SB2=64, ROWB2=1, SROW2=8",
         "ws_ptr, stride_ws, t1_ptr, stride_t1, r1_ptr, n1, s1_ptr, stride_s1, rp_ptr, stride_rp, "
         "t2_ptr, stride_t2, r2_ptr"),
        ("D=512, FP8_1=False, RD=0, SB=64, HAS2=True, PAGE2=0, RD2=0, SB2=64, ROWB2=1, SROW2=8",
         "ws_ptr, stride_ws, t1_ptr, stride_t1, r1_ptr, n1, s1_ptr, stride_s1, rp_ptr, stride_rp, "
         "t2_ptr, stride_t2, r2_ptr, N2"),
    ],
    # arm E (4x B300 EP4, the 099c3bd64 build with 1c3058c56's Python, 2026-11-24): the one kernel
    # left, three times (g0r3 step 709 in the warm-up, g0r2 step 2845 in q_mt4, g0r0 step 5808 in
    # j30), each a cache load. The same key appears in the tnd_ep4_9a7f runs (16 lines).
    "_heads_rope_fp8_dg_tiled_kernel": [
        ("HD=512, RD=64, INVERSE=True, HPP=4", "x_ptr, q_ptr, s_ptr, freqs_ptr, pos_ptr, H, A_M"),
    ],
    # arm H (4x B300 EP4, the integrated tree with 463f56a02, 2026-11-24): the pre-only mHC row
    # pair, once on each of ranks 0 and 1 (steps 798, 1414), cache loads. The same two keys in
    # the tnd_rep4 and tnd_ep4_padrow runs (48 lines).
    "_hc_post_pre_kernel": [
        ("D=4096, HC=4, MIX=24, BLOCK_D=512, POST=False, PRE=True, MIX_P2=32",
         "x_ptr, res_ptr, post_ptr, comb_ptr, fn_ptr, stream_ptr, pmix_ptr, psq_ptr"),
    ],
    "_hc_reduce_norm_kernel": [
        ("D=4096, HC=4, MIX=24, NSPLIT_P2=8, ITERS=20, NORM_EPS=1e-06, HC_EPS=1e-06, MIX_P2=32, "
         "BLOCK_DR=4096, PRE_IN=False",
         "stream_ptr, pmix_ptr, psq_ptr, scale_ptr, base_ptr, nw_ptr, pre_in_ptr, out_ptr, "
         "post_ptr, comb_ptr, pre_out_ptr"),
    ],
    "_combine_kernel": [
        ("B1=128, B2=1, BF=128, HAS2=False",
         "i1_ptr, stride_i1, K1, i2_ptr, stride_i2, K2, off2, idx_ptr, len_ptr, W"),
        ("B1=128, B2=512, BF=128, HAS2=True",
         "i1_ptr, stride_i1, K1, i2_ptr, stride_i2, K2, off2, idx_ptr, len_ptr, W"),
    ],
}

# What a served step decides, per kernel (each kernel's comment says why its class widens no
# access): a count, a stride that equals one, a row slice of a step's lists.
RESIDUE_STEP_ARGS = {
    "_score_tc_kernel": {"nv_ptr", "len_ptr", "S", "Kc", "kc_rows", "q_offset",
                         "tiles_per_split", "stride_ot"},
    "_score_decode_tc_kernel": {"ids_ptr", "nv_ptr", "Kc", "n_split", "stride_ib", "stride_ob"},
    "_topk_entries_kernel": {"score_ptr", "valid_ptr", "flat_ptr", "nv_ptr", "cand_ptr", "Kc", "k",
                             "offset", "stride_sb", "stride_vb", "stride_vk", "stride_ob",
                             "stride_eb", "stride_cb", "part0"},
    "_topk_flat_kernel": {"bt_ptr", "Kc", "k", "n_cols", "stride_kb", "stride_bb", "stride_ob"},
    "_table_kernel": {"K2", "stride_e", "stride_t"},
    "_gather_ws_kernel": {"r1_ptr", "N1", "n1", "r2_ptr", "N2"},
    "_combine_kernel": {"i2_ptr", "stride_i2", "K2", "off2"},
    "_argmax_part_kernel": {"stride", "V"},
    # ``NP`` (the parts) is the vocabulary over ``CH``: one class per bucket, no step decides it
    "_argmax_join_kernel": set(),
    "_index_score_gather_kernel": {"Kc", "stride_ib", "stride_ob", "stride_vb", "ids_ptr",
                                   "valid_ptr"},
    # the logged key had every argument 16-divisible but ``n_rows``: the load's launches (the
    # route calibration, the graphs) had a 16-divisible row count, the served step another
    "_heads_rope_fp8_dg_tiled_kernel": {"n_rows", "A_M", "pos_ptr"},
    # both logged keys had every argument 16-divisible but the row count (and ``nsplit``, 8 on
    # every step: the model's split, not the step's)
    "_hc_post_pre_kernel": {"n_rows"},
    "_hc_reduce_norm_kernel": {"n_rows"},
}
# The twins of logged kernels take the same step arguments: the same rule. The per-(row, head)
# FP8 de-rotation (``HPP`` 1), the tiled mHC pair.
_TWINS = {
    "_heads_rope_fp8_dg_kernel": {"n_rows", "A_M", "pos_ptr"},
    "_hc_post_pre_tiled_kernel": {"n_rows"},
    "_hc_reduce_norm_tiled_kernel": {"n_rows"},
}


def _after(name: str, cx: str, div: str) -> tuple:
    """A logged key as Triton forms it now: the unspecialised arguments leave the key (an
    int equal to 1 was a constexpr, a 16-divisible one a divisibility hint)."""
    _, _, dns = _kernel(name)
    keep = tuple(c for c in cx.split(", ") if c.split("=")[0] not in dns)
    return keep, frozenset(d for d in div.split(", ") if d and d not in dns)


def test_the_099c_residue_collapses_to_one_key_per_bucket():
    """The case the change makes true: within one set of compile-time constants, the keys the
    run compiled differ only in arguments a served step decides, and those are no longer
    specialised, so one compile serves them all. Fails on 099c3bd64: `_score_tc_kernel`
    compiled 15 keys of one bucket (``S``, ``Kc``, ``stride_ot``, ``nv_ptr``,
    ``tiles_per_split == 1``), `_topk_entries_kernel` 4 per ``BLOCK``, `_table_kernel` 3 at
    ``BLOCK2`` 2048, `_gather_ws_kernel` 2 with the second table. Fails on 1c3058c56: the
    FP8 de-rotation kernels still specialised ``n_rows``, ``A_M`` and ``pos_ptr``; on 463f56a02:
    the mHC kernels still specialised ``n_rows``."""
    for name, keys in RESIDUE.items():
        params, const, dns = _kernel(name)
        step = RESIDUE_STEP_ARGS[name]
        # a name Triton does not know is ignored silently: a typo would specialise
        assert step <= set(params) - const, (name, sorted(step - set(params)))
        assert step <= dns, f"{name}: {sorted(step - dns)} move with the step and are specialised"
        by_bucket: dict = {}
        for cx, div in keys:
            k = _after(name, cx, div)
            by_bucket.setdefault(k[0], set()).add(k[1])
        for bucket, divs in by_bucket.items():
            assert len(divs) == 1, (name, bucket, [sorted(d) for d in divs])
    for name, step in _TWINS.items():
        params, const, dns = _kernel(name)
        assert step <= set(params) - const and step <= dns, (name, sorted(step - dns))


def _cx(cx: str) -> dict:
    return {k: v for k, v in (c.split("=") for c in cx.split(", "))}


def _v4_flash():
    from tnd.kernels import v4_variant_warm as vw
    return vw, vw.Geometry()          # the defaults are V4-Flash's on the 099c3bd64 node


def test_the_variant_warm_compiles_every_bucket_the_residue_and_a_served_step_can_take():
    """Every compile-time bucket the run compiled inside a served step is in the warm's plan,
    and so is every bucket a launch can take: lanes of 1 .. 16,384 entries (decode top-k),
    1 .. 16,384 past ``topk`` (prompt top-k, at every warp count a tile's rows give), entry
    lists of 0 .. the widest (index table, chunk combine), 1 .. ``max_rows`` sampled rows
    (argmax), rows 1 .. ``max_tokens`` with ``INVERSE`` on and off (the o path's FP8
    de-rotation), the three mHC step forms on the row pair and the tiled pair. Fails on
    099c3bd64: no warm existed; on 1c3058c56: the warm left out `heads_rope_fp8_dg`; on
    463f56a02: it left out `hc_step`."""
    from tnd.kernels.argmax_rows import chunk_for, parts_for
    from tnd.kernels.v4_fi_sparse_decode import table_block
    from tnd.kernels.v4_flashmla_prefill import combine_block
    from tnd.kernels.v4_index_score import TOPK_FLAT_MAX_KC, _topk_flat_warps, topk_block
    vw, g = _v4_flash()
    buckets = {(lc.launcher,) + lc.bucket for lc in vw.plan(g)}
    flat = lambda blk, rows: ("topk_flat_from_keys", "BLOCK", blk, "warps",  # noqa: E731
                              _topk_flat_warps(blk, rows))
    ent = lambda blk, f, rows: ("topk_entries", "BLOCK", blk, "HAS_FLAT", f, "LOW", 0,  # noqa: E731
                                "warps", _topk_flat_warps(blk, rows))
    # the residue
    for cx, _ in RESIDUE["_topk_flat_kernel"]:
        assert flat(int(_cx(cx)["BLOCK"]), g.max_rows) in buckets, cx
    for cx, _ in RESIDUE["_topk_entries_kernel"]:
        c = _cx(cx)
        for rows in (1, g.max_tokens):          # the log does not say which warp count
            assert ent(int(c["BLOCK"]), c["HAS_FLAT"] == "True", rows) in buckets, (cx, rows)
    for cx, _ in RESIDUE["_table_kernel"]:
        assert ("index_table", "HAS2", True, "BLOCK2", int(_cx(cx)["BLOCK2"])) in buckets, cx
    for cx, _ in RESIDUE["_argmax_part_kernel"]:
        assert ("argmax_rows", "CH", int(_cx(cx)["CH"]), "torch.bfloat16") in buckets, cx
    widths = vw.argmax_widths(g)
    np2 = {1 << (-(-g.vocab // ch) - 1).bit_length() for ch in widths}
    for cx, _ in RESIDUE["_argmax_join_kernel"]:
        assert int(_cx(cx)["NP2"]) in np2, cx
    for cx, _ in RESIDUE["_score_decode_tc_kernel"]:
        assert ("index_score_decode_tc", "KEY", _cx(cx)["KEY"] == "True") in buckets, cx
    assert ("index_score_gathered", "KEY", False, "MASK", False) in buckets
    assert ("index_score_prompt", "VIS", 1) in buckets
    for cx, _ in RESIDUE["_combine_kernel"]:
        c = _cx(cx)
        want = (("combine_indices", "HAS2", True, "B2", int(c["B2"])) if c["HAS2"] == "True"
                else ("combine_indices", "HAS2", False))
        assert want in buckets, cx
    for cx, _ in RESIDUE["_gather_ws_kernel"]:
        assert ("gather_workspace", "HAS2", _cx(cx)["HAS2"] == "True") in buckets, cx
    for cx, _ in RESIDUE["_heads_rope_fp8_dg_tiled_kernel"]:
        c = _cx(cx)
        assert ("heads_rope_fp8_dg", "HPP", int(c["HPP"]), "INVERSE", c["INVERSE"] == "True") \
            in buckets, cx
    for (cx, _), (rcx, _) in zip(RESIDUE["_hc_post_pre_kernel"], RESIDUE["_hc_reduce_norm_kernel"]):
        c = _cx(cx)            # a row-pair key (the tiled pair's keys carry BLOCK_M)
        assert ("hc_step", "TILED", False, "POST", c["POST"] == "True", "PRE", c["PRE"] == "True") \
            in buckets, (cx, rcx)
    for tiled in (False, True):                   # V4-Flash: D 4,096 in 8 splits, tiled on
        for post, pre in ((False, True), (True, True), (True, False)):
            assert ("hc_step", "TILED", tiled, "POST", post, "PRE", pre) in buckets, (tiled, post)
    assert not any(b[0] == "hc_step" and b[2]
                   for b in ((lc.launcher,) + lc.bucket for lc in vw.plan(
                       vw.Geometry(hc_tiled=False))))
    from tnd.kernels.v4_decode_fused import rope_fp8_tile_heads
    for rows in range(1, g.max_tokens + 1):       # the o path de-rotates every row of a step
        for inverse in (True, False):
            assert ("heads_rope_fp8_dg", "HPP", rope_fp8_tile_heads(rows, g.attn_heads),
                    "INVERSE", inverse) in buckets, (rows, inverse)
    # every bucket a launch can take
    lane = -(-g.max_ctx // g.ratio)
    for kc in range(1, min(lane, TOPK_FLAT_MAX_KC) + 1):
        assert flat(topk_block(kc), 1) in buckets, kc
        assert flat(topk_block(kc), g.max_rows) in buckets, kc
    for kc in range(g.topk + 1, min(lane, TOPK_FLAT_MAX_KC) + 1, 7):
        for rows in (1, 511, 512, g.max_tokens):
            for f in (False, True):
                assert ent(topk_block(kc), f, rows) in buckets, (kc, rows, f)
    widest = max(g.topk, -(-g.max_ctx // g.max_ratio))
    for k2 in range(1, widest + 1):
        assert ("index_table", "HAS2", True, "BLOCK2", table_block(k2)) in buckets, k2
        assert ("combine_indices", "HAS2", True, "B2", combine_block(k2)) in buckets, k2
    for r in range(1, g.max_rows + 1):
        assert chunk_for(g.vocab, parts_for(r, g.vocab, g.sms)) in widths, r


def test_the_runner_warms_the_variants_before_the_ep_warm_with_the_models_geometry(monkeypatch):
    """Wiring and its boundary: `attach_kv_engine` warms the variants first, on every path
    (the EP warm after it), and the V4 model hands the warm its indexer, its layers' ratios
    and window, and the runner's pool: the widest lane follows ``max_blocks_per_seq``. A CPU
    device skips it. Fails on 099c3bd64: neither method exists."""
    import types
    from tnd import model_runner as mr
    from tnd.kernels import v4_variant_warm as vw
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    monkeypatch.delenv("TND_V4_MHC_TILED", raising=False)       # the default: tiled on
    got: dict = {}
    monkeypatch.setattr(vw, "run",
                        lambda g, device, bt_dtype=None, hc=None: got.update(g=g, hc=hc) or "line")
    attn = lambda r, idx=None: types.SimpleNamespace(  # noqa: E731
        compress_ratio=r, window_size=128, indexer=idx, n_heads=64, head_dim=512,
        rope_head_dim=64)
    idx = types.SimpleNamespace(n_heads=64, head_dim=128, index_topk=512)
    hc_fn = torch.zeros(24, 4 * 4096)
    hc = dict(hc_mult=4, hc_attn_fn=hc_fn, hc_attn_scale=torch.ones(3), hc_attn_base=torch.zeros(24),
              attn_norm_weight=torch.ones(4096), hc_sinkhorn_iters=20, norm_eps=1e-6, hc_eps=1e-6)
    model = types.SimpleNamespace(
        stack=types.SimpleNamespace(blocks=[types.SimpleNamespace(attn=attn(0), **hc),
                                            types.SimpleNamespace(attn=attn(4, idx)),
                                            types.SimpleNamespace(attn=attn(128))]),
        _indexed_ratio=lambda: 4, vocab_size=129280, _bt_like=None)
    model.warm_kernel_variants = types.MethodType(V4ForCausalLM.warm_kernel_variants, model)
    order: list = []
    runner = types.SimpleNamespace(
        model=model, device="cuda:0", _kvb=types.SimpleNamespace(block_size=128),
        max_blocks_per_seq=2126, max_batch_size=128, max_num_batched_tokens=16512,
        _kv_grower=None, _ep_warm_wanted=lambda: True,
        _warm_serve_steps_ep=lambda: order.append("ep"))
    runner._warm_kernel_variants = lambda: (
        order.append("variants"), mr.GenerationModelRunner._warm_kernel_variants(runner))
    mr.GenerationModelRunner.attach_kv_engine(runner, lambda n: True, keep_util_share=True)
    assert order == ["variants", "ep"]
    g = got["g"]
    assert (g.heads, g.dim, g.topk, g.ratio, g.max_ratio, g.window) == (64, 128, 512, 4, 128, 128)
    assert (g.max_ctx, g.max_rows, g.max_tokens, g.vocab) == (2126 * 128, 128, 16512, 129280)
    assert (g.attn_heads, g.head_dim, g.rope_dim) == (64, 512, 64)
    assert (g.hc_dim, g.hc_tiled) == (4096, True)
    h = got["hc"]
    assert h["fn"] is hc_fn and (h["hc_mult"], h["iters"], h["norm_eps"], h["hc_eps"]) == \
        (4, 20, 1e-6, 1e-6)
    got.clear()
    runner.device = "cpu"
    mr.GenerationModelRunner._warm_kernel_variants(runner)
    assert not got
