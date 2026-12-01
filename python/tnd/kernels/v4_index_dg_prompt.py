"""The prompt step's indexer score on DeepGEMM's ``fp8_fp4_mqa_logits``.

The CSA indexer's prompt-side score (`tnd.dsa_index._select_shared_keys_glue`, the
chunk and ragged roads) can run on DeepGEMM's MXFP4 MQA-logits kernel where that
kernel can run: an SM100-family GPU (B200, B300), 64 index heads x 128, and a
``deep_gemm`` that has ``fp8_fp4_mqa_logits``. Elsewhere it runs TND's tcgen05 score
(`tnd.kernels.v4_index_score_tc._score_tc_kernel`) and says why once in the log.

Who decides (since the 2026-11-22 merge with develop): the serving gate is
`tnd.dsa_index.prompt_dg_wanted`. The runner times both routes per context bucket at
load (`V4ForCausalLM._calibrate_prompt_score`) and takes DeepGEMM where it is faster
and its top-k agrees up to bf16 ties. ``TND_V4_PROMPT_SCORE=dg`` forces DeepGEMM,
``native`` or ``tnd`` forces TND's kernel. `prompt_dg_on` and `wanted` below keep the
branch's earlier rule (DeepGEMM unless ``tnd``); the serving path no longer calls them.

WHY. One score tile deep in a session (1,820 rows x 36,864 entries, 64 heads x 128,
1x B200, 2026-11-21): TND's kernel 906.7 us (bf16 operands, fp32 scores), DeepGEMM
MXFP4 289.7 us (262.3 with its schedule metadata); 4,096 x 53,248: 2,836.5 against
887.6 us. TND's kernel is bound by its fp32 epilogue (two CUDA-core instructions per
key, row and head); DeepGEMM's is warp-specialized. SGLang and vLLM score V4's
prompt indexer with this kernel.

WHAT CHANGES IN THE NUMBERS. V4's index queries and keys are already MXFP4 values
stored as bf16 (`fp4_act_quant`), so `mx4_pack` recovers them exactly and the
products are the same. Three things differ from TND's kernel: the fp32 summation
order, the head weights rounded to bf16 (DeepGEMM's SM100 form takes bf16 weights),
and the scores written as bf16. The last two make more near-ties, which the top-k
breaks to the lower entry as always; a row's selected set can differ where two
entries' scores round together. `selection_agreement` counts those rows.

WHY IT IS THE DEFAULT (2026-11-22). Measured on 1x B200, V4-Flash:
* Selection: over 4,128,768 prompt rows at 65k and 131k context, 98.3 % of rows
  select a set that differs from TND's fp32 score, by 3.5 of 512 ids on average and
  25 at most (results/2026-11-21_v4_prompt_wide_topk_b200/results/census/chunk_dg_agree.log,
  ``TND_V4_PROMPT_SCORE_AGREE``). These are bf16 near-ties; SGLang and vLLM score
  with the same kernel and the same bf16 logits and weights.
* Accuracy: the needle check found 24 of 24 needles on both routes
  (results/2026-11-21_v4_prompt_wide_topk_b200/indexer_topk/needle5_base and
  .../combined/needle5_dg). Greedy turn-1 replies differ in wording between the routes.
* Served ``j4`` (4 sessions x ~200k tokens x 8 turns): 230.1 -> 246.0 tok/s, cold TTFT
  p50 20.4 -> 17.7 s.

Inputs DeepGEMM takes (SM100, ``csrc/apis/attention.hpp``): ``q`` = (codes int8
``[n, H, D/2]``, scales int32 ``[n, H]``: four UE8M0 bytes), ``kv`` = (codes int8
``[Kc, D/2]``, scales int32 ``[Kc]``), ``weights`` bf16 ``[n, H]`` (rows 16-byte
aligned), ``cu_seq_len_k_start`` / ``cu_seq_len_k_end`` int32 ``[n]``: row ``i``
scores entries ``[ks[i], ke[i])``. Here ``ks = 0`` and ``ke`` = the row's visible
count, so the kernel skips what the row cannot see; the columns past ``ke`` are
not written and the top-k masks them (`topk_entries(n_vis=)`).
"""
from __future__ import annotations

import functools
import logging
import os

import torch

logger = logging.getLogger(__name__)

H_SUPPORTED = (64,)
D_SUPPORTED = (128,)


def prompt_dg_on() -> bool:
    """The DeepGEMM prompt score is wanted: unset or ``dg`` = yes, ``tnd`` (or any
    other value) = TND's kernel. Whether it can run on this GPU is `wanted`'s
    question. Read per call, so a test can set the env."""
    return os.environ.get("TND_V4_PROMPT_SCORE", "dg").strip().lower() in ("", "dg")


@functools.cache
def _route_reason(device_index: int, H: int, D: int) -> str:
    """"" when the route can run here, else why not (logged once per reason)."""
    if H not in H_SUPPORTED or D not in D_SUPPORTED:
        return f"{H} heads x {D}: DeepGEMM's MXFP4 MQA logits is wired for 64 x 128 only"
    if not torch.cuda.is_available():
        return "no CUDA"
    major, _ = torch.cuda.get_device_capability(device_index)
    if major != 10:
        return f"sm_{major}x: the MXFP4 MQA logits kernel is SM100-family only"
    try:
        import deep_gemm
    except Exception as e:  # noqa: BLE001 -- any import failure is a reason
        return f"deep_gemm does not import ({str(e)[:120]})"
    if not hasattr(deep_gemm, "fp8_fp4_mqa_logits"):
        return "this deep_gemm has no fp8_fp4_mqa_logits"
    return ""


def wanted(q: torch.Tensor, keys: torch.Tensor) -> bool:
    """The route is wanted (`prompt_dg_on`) and this call can take it (CUDA, sm_100/103,
    64 heads x 128, DeepGEMM importable). A reason it cannot is logged once."""
    if not prompt_dg_on() or not q.is_cuda:
        return False
    why = _route_reason(q.device.index or 0, int(q.shape[-2]), int(q.shape[-1]))
    if why:
        _log_once(why)
        return False
    if torch.cuda.is_current_stream_capturing() and not _WARM:
        return False                       # DeepGEMM compiles on its first call: not inside a capture
    return True


_LOGGED: set = set()
_WARM = False


def _log_once(why: str) -> None:
    if why not in _LOGGED:
        _LOGGED.add(why)
        logger.info("V4 indexer: prompt score stays on TND's kernel (DeepGEMM's MXFP4 MQA logits "
                    "cannot run here: %s)", why)


class Prepared:
    """One call's packed operands: queries and keys as MXFP4, weights as bf16."""

    def __init__(self, q: torch.Tensor, keys: torch.Tensor, head_weights: torch.Tensor):
        from tnd.kernels.v4_index_score_tc import mx4_pack
        H, D = int(q.shape[-2]), int(q.shape[-1])
        n = q.numel() // (H * D)
        qc, qs = mx4_pack(q.reshape(n * H, D))
        kc, ks = mx4_pack(keys.reshape(-1, D))
        self.q = (qc.view(torch.int8).view(n, H, D // 2), qs.view(torch.int32).view(n, H))
        self.kv = (kc.view(torch.int8), ks.view(torch.int32).view(-1))
        self.w = head_weights.reshape(n, H).to(torch.bfloat16).contiguous()
        self.Kc = int(self.kv[0].shape[0])
        self.zeros = torch.zeros(n, dtype=torch.int32, device=q.device)
        self.full = torch.full((n,), self.Kc, dtype=torch.int32, device=q.device)


def score(prep: Prepared, sl: slice, n_vis: torch.Tensor | None) -> torch.Tensor:
    """bf16 ``[rows, Kc]`` scores of rows ``sl``; with ``n_vis`` the columns at or
    past a row's count are not written (mask them in the top-k). ``n_vis`` int32 and
    contiguous costs no conversion launch.

    With DeepGEMM's schedule (`get_mqa_logits_metadata`, one small launch per tile):
    its persistent CTAs split the tile's (rows, entries) work evenly instead of by row
    blocks. One tile 1,820 x 36,864 on 1x B200: 289.7 us without, 262.3 us with."""
    global _WARM
    import deep_gemm
    ke = prep.full[sl] if n_vis is None else n_vis.reshape(-1)
    if ke.dtype != torch.int32 or not ke.is_contiguous():
        ke = ke.to(torch.int32).contiguous()
    ks = prep.zeros[sl]
    meta = deep_gemm.get_mqa_logits_metadata(ks, ke, prep.Kc, int(prep.q[0].shape[1]))
    out = deep_gemm.fp8_fp4_mqa_logits(
        (prep.q[0][sl], prep.q[1][sl]), prep.kv, prep.w[sl], ks, ke, prep.Kc, schedule_meta=meta)
    _WARM = True
    return out


def selection_agreement(q: torch.Tensor, keys: torch.Tensor, head_weights: torch.Tensor,
                        n_vis: torch.Tensor | None, k: int) -> dict:
    """Rows whose top-``k`` set differs between TND's score (fp32) and this route
    (bf16), on the same inputs. For the numerics record, not the serving path."""
    from tnd.kernels.v4_index_score import index_score_prompt, topk_entries
    prep = Prepared(q, keys, head_weights)
    n = prep.w.shape[0]
    ref = topk_entries(index_score_prompt(q, keys, head_weights, n_vis=n_vis), k)[0]
    got = topk_entries(score(prep, slice(0, n), n_vis), k, n_vis=n_vis)[0]
    r, g = ref.sort(-1).values, got.sort(-1).values
    hit = r.gather(1, torch.searchsorted(r, g).clamp(max=max(r.shape[1] - 1, 0))) == g
    moved = (g.shape[1] - hit.sum(-1)).float()            # ids of this route the reference lacks
    differ = moved > 0
    return {"rows": n, "rows_differ": int(differ.sum()), "max_ids_moved": int(moved.max().item()) if n else 0,
            "mean_ids_moved": float(moved.mean().item()) if n else 0.0}


# ---- the numerics record (measurement runs only) ------------------------------------
# TND_V4_PROMPT_SCORE_AGREE=1 (with the DeepGEMM route taken): every prompt score tile
# also runs TND's fp32 route and counts the rows whose top-k set differs; the totals
# print at exit. It doubles the score work: never on a timed run.
AGREE = {"calls": 0, "rows": 0, "rows_differ": 0, "ids_moved": 0, "max_ids_moved": 0}


def agree_on() -> bool:
    return os.environ.get("TND_V4_PROMPT_SCORE_AGREE", "0") == "1"


def record_agreement(q, keys, head_weights, n_vis, k: int) -> None:
    a = selection_agreement(q, keys, head_weights, n_vis, k)
    if not AGREE["calls"]:
        import atexit
        atexit.register(lambda: print(f"[TND_V4_PROMPT_SCORE_AGREE] {AGREE}", flush=True))
    AGREE["calls"] += 1
    AGREE["rows"] += a["rows"]
    AGREE["rows_differ"] += a["rows_differ"]
    AGREE["ids_moved"] += int(round(a["mean_ids_moved"] * a["rows"]))
    AGREE["max_ids_moved"] = max(AGREE["max_ids_moved"], a["max_ids_moved"])
