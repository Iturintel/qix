"""TP Phase 0 — Qwen2.5-7B TP=2 vs TP=1 parity rig (T5).

Dual-use pytest module + CLI with a single-line JSON summary, mirroring
``tests/test_ep_parity_deepseek.py`` 1:1 in structure (``run_parity`` + gate
block + ``grep '^{'``-able JSON, capabilities gating, no network in the pytest
path). This is task **T5** of
the TP phase 0 dense design:

- launch 2 processes (torchrun-compatible env: ``MASTER_ADDR``/``MASTER_PORT``
  from the parent, ``RANK``/``WORLD_SIZE``/``LOCAL_RANK`` in each child), real
  Qwen2.5-7B weights (env ``QWEN25_7B_PATH`` or HF id ``Qwen/Qwen2.5-7B``,
  bf16), a fixed prompt set **replicated on every rank** (TP shards weights,
  not the batch — every rank sees every token), greedy decode for T tokens.
- Baseline: the SAME TP code path at ``TND_TP_WORLD_SIZE=1`` on one GPU.
  Third reference: the pre-TP path, reached ONLY by not attaching a
  ``TpGroup`` (plan composition rule 2 — never a runtime branch).

Gate (identical semantics to the EP/GLM-5.2 gate): **cos >= 0.999 pooled over
positions 1..T-1 AND argmax agreement at ALL positions; position-0 cos is
informational** (``threshold_positions: "1..T-1"``). Positions are GENERATION
positions: position 0 is the prefill last-row logits (produces the first
generated token), positions 1..T-1 are the decode-step logits. Expected
residual TP=2 vs TP=1 (plan, §Parity rig design): small but **not**
near-bitwise — the per-rank GEMMs tile differently and the all-reduce
summation order differs from the single-GPU run, unlike EP's
packet-composition independence. TP=1 vs pre-TP is asserted **token-exact**
(strictly stronger than the cos gate): at world=1 the collectives are local
no-ops, so the two runs are bitwise the same computation.

Also asserted (plan composition rules + T5 acceptance):

- **Law 4, anti-mock**: a rank-patterned partial sum through
  ``all_reduce_sum`` — rank r fills only its stride-``N`` column stripe with
  1.0 (bf16-exact) and the reduced tensor must come back all-ones. A mock wire
  (or a silently-local reduce) returns the rank's own stripe and fails on the
  peer columns. Run per rank on the SAME group the parity run used.
- **Collective budget**: ``collective_counts(group)`` deltas around one decode
  step must be exactly ``2·L + 1`` all-reduces (2 per layer + 1 embed) and 1
  all-gather — **57 + 1 at Qwen2.5-7B's 28 layers** (plan §"The layer as two
  glue points"). Asserted at world=1 too: rule 2 says the same call sites run
  with degenerate collectives, so the count is world-independent.
- **Cross-rank token identity**: every rank's greedy token ids are identical
  (the sampler is replicated and consumes post-all-gather logits, so identical
  logits ⇒ identical tokens — ``sampler.py:84,120``).
- **Vocab width**: the logits every run hands the sampler are
  ``config.vocab_size`` wide (``vocab_unpadded``), never the padded shard width
  — pad columns are the gather's ``-inf`` responsibility, not the sampler's.
- **KV invariants per rank**: blocks outside the assigned range bitwise
  untouched, written K/V rows finite. Device KV shards by KV head; block
  metadata is head-count-free and identical per rank.

**Prompt discipline.** Unlike the EP rig there is no LOCKSTEP-M constraint
(every rank runs the identical replicated batch), so prompts are **ragged and
never padded**. That side-steps the pad-induced near-tie lesson recorded at
``tests/test_ep_parity_deepseek.py:89-103`` (pad tokens after a prompt produce
junk near-tie last-row distributions and greedy feedback amplifies an argmax
coin-flip into a spurious gate failure) at the source: no pad token is ever
appended here. The residual near-tie risk is real for TP (reduction order
differs), so the per-prompt report carries ``min_top2_gap_informational`` —
a gate failure with a tiny top-2 gap is a near-tie flip, not a broken shard.

**As a CLI** (the mode to run on the 2× A100-40 box; downloads the weights via
``huggingface_hub.snapshot_download`` when not found locally)::

    python tests/test_tp_parity_qwen.py --out /tmp/tp-parity --tokens 16 --world-size 2
    python tests/test_tp_parity_qwen.py --world-size 1     # degenerate self-check

or in one command with the environment already right (NCCL preload, port
family, GPU preflight)::

    bench_scripts/tp_parity_qwen.sh --tokens 16

**As pytest**::

    pytest tests/test_tp_parity_qwen.py -q

- ``TestTpParityGateMath`` runs anywhere (synthetic gate-math unit tests).
- ``TestTpParityWorld1`` is gated on CUDA + real weights present locally + the
  ``tnd_tp`` op library; it never downloads.
- ``TestTpParityWorld2`` additionally needs 2 GPUs and the T2 loader shard seam
  (``tnd.config.tp_shard_dims`` + ``tnd.model_loader.shard_tensor``).

Scope: T5 is the **eager** gate. T6 adds coordinated CUDA-graph capture,
replay==eager token-exactness per bucket and the zero-Python profile on top of
this rig (the ``graph_capture_probes`` / ``zero_python_profile`` shape in
``tests/test_ep_parity_deepseek.py:610-740``); those JSON keys are not emitted
here.

Seams this file writes against (fixed by the plan; owned by the sibling
tasks): the op surface ``tnd._tp_ops`` (``tp_ops_available``,
``make_tp_group(world, rank, hidden)``, ``all_reduce_sum``, ``all_gather``,
``collective_counts``) from T1, the loader shard hook
``tnd.model_loader.shard_tensor`` + the ``tnd.config.tp_shard_dims`` geometry
from T2 (both already on this branch), and the model attach hook
``model.attach_tp_group(group)`` from T3 (the
``_ep_runner.py:192-197`` ``attach_ep_dispatcher`` idiom). Anything not yet
built makes the rig SKIP with the reason, never pass.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import unittest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)

HF_REPO = "Qwen/Qwen2.5-7B"
PATH_ENV = "QWEN25_7B_PATH"
COS_THRESHOLD = 0.999
# Fixed prompt set, REPLICATED on every rank (TP shards weights, not the
# batch). Ragged lengths are fine and deliberately unpadded — see the module
# docstring's prompt-discipline note. Deterministic-continuation prompts keep
# the top-2 logit gap wide so a reduction-order residual cannot flip argmax.
DEFAULT_PROMPTS = [
    "List the first five prime numbers now.",
    "Name the four seasons of the year.",
    "List the first ten letters of alphabet.",
    "Count from one to ten in Spanish.",
]
# Plan §"The layer as two glue points": 2 all-reduces per layer (o_proj,
# down_proj) + 1 embedding all-reduce, and 1 logits all-gather, per token step.
# At Qwen2.5-7B's 28 layers that is the plan's gate figure of 57 + 1.
AR_PER_LAYER = 2
AR_EMBED = 1
AG_PER_STEP = 1
PLAN_LAYERS = 28
PLAN_ALL_REDUCES_PER_STEP = AR_PER_LAYER * PLAN_LAYERS + AR_EMBED  # 57
_PAGE = 16
# TP port family (plan §Rank-0 broadcast design): NCCL bootstrap MASTER_PORT+3,
# batch channel MASTER_PORT+4. EP owns +1 (its NCCL bootstrap) and +2 (convoy).
_TP_PORT_OFFSETS = (0, 3, 4)

_ASSUMPTIONS = [
    "op seam per the plan's fixed contract: tnd._tp_ops.{tp_ops_available, "
    "make_tp_group(world, rank, hidden), all_reduce_sum, all_gather, "
    "collective_counts}; world==1 degenerates to a local no-op through the "
    "SAME call sites (composition rule 2)",
    "model attach hook is model.attach_tp_group(group) (the "
    "attach_ep_dispatcher idiom, _ep_runner.py:192-197); the per-module "
    "engagement count probes a _tp_group attribute and is INFORMATIONAL — the "
    "hard engagement proof is the peer-byte probe + the collective counts",
    "the collective count is measured around one DECODE step where every row "
    "is a sampled row, so the all-gather's sample-row slicing (T3) is "
    "exercised but not isolated; a prefill step gathers over all prefill rows",
    "T5 is eager-only: coordinated capture, replay==eager and the zero-Python "
    "profile are T6 and are not asserted here",
    "GPU validation pending: authored without CUDA/NCCL access — "
    "every runtime gate in this file is PENDING, not "
    "passing; run bench_scripts/tp_parity_qwen.sh on the 2x A100-40 box",
]


# ----------------------------------------------------------------------
# Capabilities / weight location (no network in the pytest path).
# ----------------------------------------------------------------------
def _load_tp_library() -> tuple[bool, str]:
    import glob

    import torch

    for pat in ("libtnd_tp*.so", "libtnd_paged_cuda*.so"):
        for so in sorted(glob.glob(os.path.join(_BUILD_DIR, pat))):
            try:
                torch.ops.load_library(so)
            except Exception:  # noqa: BLE001 — wrong arch/stale build
                pass
    try:
        from tnd import _tp_ops
        if _tp_ops.tp_ops_available():
            return True, ""
        return False, "torch.classes.tnd_tp.TpGroup not registered"
    except Exception as e:  # noqa: BLE001
        return False, (
            f"tnd._tp_ops unavailable: {e}; "
            "build with -DTND_ENABLE_TP=ON (T1)"
        )


def _capabilities() -> tuple[bool, str]:
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA"
        ok, why = _load_tp_library()
        if not ok:
            return ok, why
        import tnd.model_loader  # noqa: F401
        import tnd.models.llama  # noqa: F401
        from tnd.kv_cache import PagedKVCache  # noqa: F401
        from transformers import AutoTokenizer  # noqa: F401
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"setup error: {e}"


def _loader_tp_seam() -> tuple[bool, str]:
    """T2 sharded-load seam: ``tnd.config.tp_shard_dims`` deduces this rank's
    geometry from env ``TND_TP_WORLD_SIZE`` / ``TND_TP_RANK`` and
    ``tnd.model_loader.shard_tensor`` slices each materialized host tensor per
    fusion role before it reaches the device."""
    try:
        from tnd.config import tp_shard_dims  # noqa: F401
        from tnd.model_loader import shard_tensor  # noqa: F401
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, (
            f"T2 sharded load not found (tnd.config.tp_shard_dims / "
            f"tnd.model_loader.shard_tensor): {e}; "
            "run --world-size 1 for the degenerate path"
        )


def _missing_weight_files(directory: str) -> list:
    if not os.path.isdir(directory):
        return ["<directory>"]
    index_path = os.path.join(directory, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        needed = sorted(set(weight_map.values())) + ["config.json"]
    elif os.path.exists(os.path.join(directory, "model.safetensors")):
        needed = ["config.json", "model.safetensors"]
    else:
        return ["model.safetensors.index.json"]
    return [n for n in needed if not os.path.exists(os.path.join(directory, n))]


def _locate_weights() -> tuple[str | None, str]:
    """(path, detail) for ALREADY-downloaded weights; never touches network."""
    env = os.environ.get(PATH_ENV)
    if env:
        missing = _missing_weight_files(env)
        if missing:
            return None, f"{PATH_ENV}={env} is missing files, e.g. {missing[:3]}"
        return env, f"{PATH_ENV}={env}"
    try:
        from huggingface_hub import scan_cache_dir
        for r in scan_cache_dir().repos:
            if r.repo_id != HF_REPO or r.repo_type != "model":
                continue
            for rev in r.revisions:
                snap = str(rev.snapshot_path)
                if not _missing_weight_files(snap):
                    return snap, f"HF cache snapshot {rev.commit_hash[:8]}"
    except Exception as e:  # noqa: BLE001
        return None, f"HF cache scan failed: {e}"
    return None, (
        f"weights for {HF_REPO} not found locally; set {PATH_ENV} or run "
        "this file as a CLI (it downloads via snapshot_download)"
    )


_OK, _SKIP = _capabilities()
_WEIGHTS_PATH, _WEIGHTS_DETAIL = _locate_weights()
_SEAM_OK, _SEAM_SKIP = _loader_tp_seam() if _OK else (False, _SKIP)


# ----------------------------------------------------------------------
# TP op shims — thin wrappers over the sanctioned seam ``tnd._tp_ops`` (it
# resolves the holder-method vs free-op convention once, the way
# ``_ep_ops.py`` does for ``tnd_ep``).
# ----------------------------------------------------------------------
def _make_tp_group(world_size: int, rank: int, hidden: int):
    from tnd import _tp_ops

    return _tp_ops.make_tp_group(world_size, rank, hidden)


def _all_reduce_sum(group, x):
    from tnd import _tp_ops

    return _tp_ops.all_reduce_sum(group, x)


def _collective_counts(group) -> tuple[int, int]:
    """(all_reduce_calls, all_gather_calls) telemetry off the ``TpGroup``."""
    from tnd import _tp_ops

    ar, ag = _tp_ops.collective_counts(group)
    return int(ar), int(ag)


def attach_tp_group(model, group) -> int:
    """Attach the group to the model (the plan's post-load hook).

    ``model.attach_tp_group`` is the contract (T3, the
    ``attach_ep_dispatcher`` idiom at ``_ep_runner.py:192-197``): it walks the
    stack so the embed all-reduce, every layer's two glue points and the
    lm_head all-gather all see the same group. Passing None detaches — how the
    **pre-TP reference run** is reached (composition rule 2: only by NOT
    attaching, never a runtime branch). A model without the hook is a T3 gap,
    not something to paper over: abort loudly (Law 1).

    Returns the number of modules observed carrying a group — informational
    (it probes the ``_tp_group`` attribute name); the hard engagement proof is
    the peer-byte probe plus the collective counts.
    """
    hook = getattr(model, "attach_tp_group", None)
    if not callable(hook):
        raise RuntimeError(
            f"{type(model).__name__} has no attach_tp_group hook — the TP "
            "forward wiring (plan T3) is not on this build. The rig refuses "
            "to run a model that cannot receive the group."
        )
    hook(group)
    return sum(
        1 for m in model.modules()
        if getattr(m, "_tp_group", None) is not None
    )


def _free_port_family(tries: int = 64) -> int:
    """A base port whose whole TP family (base, +3 NCCL bootstrap, +4 batch
    channel) is bindable — the plan's port family. EP owns +1/+2, so a live EP
    group and this rig never collide; re-testing the offsets (rather than
    trusting base+3) keeps a busy offset from turning into an NCCL bootstrap
    HANG instead of a clean failure."""
    import socket

    for _ in range(tries):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            base = int(probe.getsockname()[1])
        held = []
        try:
            for off in _TP_PORT_OFFSETS:
                s = socket.socket()
                s.bind(("127.0.0.1", base + off))
                held.append(s)
            return base
        except OSError:
            continue
        finally:
            for s in held:
                s.close()
    raise RuntimeError(
        f"no free TP port family (base, +3, +4) after {tries} tries")


def _file_barrier(out_dir: str, tag: str, rank: int, world: int,
                  timeout_s: float = 600.0) -> None:
    import glob
    import time

    open(os.path.join(out_dir, f".barrier-{tag}-{rank}"), "w").close()
    deadline = time.time() + timeout_s
    while len(glob.glob(os.path.join(out_dir, f".barrier-{tag}-*"))) < world:
        if time.time() > deadline:
            raise TimeoutError(
                f"barrier {tag!r}: {world} ranks did not arrive in {timeout_s}s")
        time.sleep(0.05)


# ----------------------------------------------------------------------
# Model loading / cache construction.
# ----------------------------------------------------------------------
def _load_model_for_tp(model_path: str, rank: int, world_size: int,
                       device: str):
    """Load Qwen2.5-7B with this rank's TP env pinned.

    The env is set HERE (before the load walks run, so ``shard_tensor`` and the
    sharded module construction both read the same geometry) and restored
    after. ``world_size == 1`` is NOT the pre-TP load with the env absent — it
    is the TP code path at world=1, whose shards are identity (plan rule 2);
    the pre-TP reference is reached by detaching the group, not by reloading.
    """
    from tnd.model_loader import load_model

    if world_size > 1:
        ok, why = _loader_tp_seam()
        if not ok:
            raise RuntimeError(why)
    prev = {k: os.environ.get(k) for k in ("TND_TP_WORLD_SIZE", "TND_TP_RANK")}
    os.environ["TND_TP_WORLD_SIZE"] = str(world_size)
    os.environ["TND_TP_RANK"] = str(rank)
    try:
        model, cfg = load_model(model_path, dtype="bfloat16", device=device)
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return model, cfg


def _rank_local_kv_dims(model) -> tuple[int, int]:
    """(num_kv_heads, head_dim) as the CONSTRUCTED model actually built them.

    Single source of truth: the KV cache must match whatever the sharded
    construction produced, so read it off the attention module rather than
    re-deducing the geometry a second time (plan rule 5 — deduce once)."""
    attn = model.layers[0].self_attn
    return int(attn.num_kv_heads), int(attn.head_dim)


def _build_cache(cfg, model, max_rows: int, blocks_per_seq: int, device: str):
    """One dense ``PagedKVCache`` sized with the RANK-LOCAL KV-head count, with
    spare blocks left unassigned (the KV-invariant snapshot region)."""
    import torch
    from tnd.kv_cache import PagedKVCache

    num_kv_heads, head_dim = _rank_local_kv_dims(model)
    return PagedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_blocks=max_rows * blocks_per_seq + 8,
        block_size=_PAGE,
        dtype=torch.bfloat16,
        device=device,
    )


# ----------------------------------------------------------------------
# Greedy decode driver (dense path: no attention runner to prepare — the
# decode kernel reads the paged cache directly, ``attention.py:461``). EOS
# deliberately ignored — the rig compares logits at fixed positions, not text.
# ----------------------------------------------------------------------
def _t(values, device, dtype=None):
    import torch

    return torch.tensor(list(values), dtype=dtype or torch.long, device=device)


def _prefill_step(model, cache, id_lists: list, bps: int, device: str):
    """Ragged prefill of the whole replicated batch; returns [num_tokens, V]."""
    import itertools

    import torch

    plens = [len(e) for e in id_lists]
    qsl = [0] + list(itertools.accumulate(plens))
    with torch.inference_mode():
        return model(
            token_ids=_t((t for e in id_lists for t in e), device),
            positions=_t((j for pl in plens for j in range(pl)), device),
            kv_cache=cache,
            slot_mapping=_t(
                (i * bps * _PAGE + j
                 for i, pl in enumerate(plens) for j in range(pl)), device),
            block_table=_t(
                [[i * bps + b for b in range(bps)] for i in range(len(plens))],
                device),
            seq_lens=_t(plens, device),
            query_start_loc=_t(qsl, device),
            num_decodes=0, num_prefills=len(plens), max_seq_len=max(plens),
        )


def _decode_step(model, cache, plens: list, cur: list, g: int, bps: int,
                 device: str):
    """One decode step for generation position ``g`` (>=1); [B, V] logits.

    Every row is a sampled row, so the lm_head all-gather covers exactly the
    batch — the shape the collective-count probe measures."""
    import torch

    B = len(plens)
    with torch.inference_mode():
        return model(
            token_ids=_t(cur, device),
            positions=_t((pl + g - 1 for pl in plens), device),
            kv_cache=cache,
            slot_mapping=_t(
                (i * bps * _PAGE + plens[i] + g - 1 for i in range(B)), device),
            block_table=_t(
                [[i * bps + b for b in range(bps)] for i in range(B)], device),
            seq_lens=_t((pl + g for pl in plens), device),
            query_start_loc=_t(range(B + 1), device),
            num_decodes=B, num_prefills=0,
            max_seq_len=max(plens) + g,
        )


def greedy_decode(model, cache, id_lists: list, n_tokens: int,
                  device: str) -> dict:
    """Greedy-decode the pre-tokenized replicated batch; returns
    ``{idx: {"tokens": [t0..], "logits": fp32 CPU [n_tokens, V]}}`` where
    position 0 is the prefill last-row logits and 1..T-1 the decode logits."""
    import itertools

    import torch

    plens = [len(e) for e in id_lists]
    bps = (max(plens) + n_tokens + _PAGE - 1) // _PAGE
    qsl = [0] + list(itertools.accumulate(plens))

    logits = _prefill_step(model, cache, id_lists, bps, device)
    vocab = logits.shape[-1]
    out = {
        i: {"tokens": [], "logits": torch.empty(n_tokens, vocab,
                                                dtype=torch.float32)}
        for i in range(len(id_lists))
    }
    cur = []
    for i in range(len(id_lists)):
        row = logits[qsl[i + 1] - 1].float().cpu()
        out[i]["logits"][0] = row
        nxt = int(row.argmax(-1))
        out[i]["tokens"].append(nxt)
        cur.append(nxt)

    for g in range(1, n_tokens):
        step_logits = _decode_step(model, cache, plens, cur, g, bps, device)
        for i in range(len(id_lists)):
            row = step_logits[i].float().cpu()
            out[i]["logits"][g] = row
            nxt = int(row.argmax(-1))
            out[i]["tokens"].append(nxt)
            cur[i] = nxt
    return out


# ----------------------------------------------------------------------
# KV invariants (per rank): assigned blocks only, written rows finite.
# Dense layout: [num_layers, 2, num_blocks, num_kv_heads, block_size, head_dim].
# ----------------------------------------------------------------------
def _kv_snapshot(cache, n_assigned_blocks: int):
    return cache.cache[:, :, n_assigned_blocks:].clone()


def _kv_check(cache, n_assigned_blocks: int, written_slots: list,
              snapshot) -> dict:
    import torch

    dev = cache.cache.device
    untouched = bool(torch.equal(cache.cache[:, :, n_assigned_blocks:],
                                 snapshot))
    idx_b = torch.tensor([s // _PAGE for s in written_slots], device=dev)
    idx_o = torch.tensor([s % _PAGE for s in written_slots], device=dev)
    rows = cache.cache[:, :, idx_b, :, idx_o, :]
    finite = bool(torch.isfinite(rows.float()).all())
    return {
        "unused_blocks_bitwise_untouched": untouched,
        "written_kv_finite": finite,
        "n_written_slots": len(written_slots),
        "num_kv_heads": int(cache.num_kv_heads),
        "ok": untouched and finite,
    }


def _written_slots(plens: list, bps: int, n_tokens: int) -> list:
    return [
        i * bps * _PAGE + s
        for i, pl in enumerate(plens) for s in range(pl + n_tokens - 1)
    ]


# ----------------------------------------------------------------------
# Law 4 (anti-mock) + collective budget.
# ----------------------------------------------------------------------
def peer_byte_probe(group, world_size: int, rank: int, hidden: int,
                    device: str) -> dict:
    """Rank-patterned partial sum through ``all_reduce_sum`` (plan: "bytes
    actually cross ranks (anti-mock, Law 4)").

    Rank r fills ONLY its stride-N column stripe with 1.0 and leaves the peer
    stripes at 0.0 — both bf16-exact, so the reduction is exact and a
    tolerance is never needed. Every rank's partial is a different set of
    columns, so the sum over the group is all-ones. A mock wire, a
    silently-local reduce, or a reduce over the wrong communicator returns the
    rank's own stripe and leaves the peer columns at zero. Run on the SAME
    group the parity run used, so it proves that group's bytes moved.
    """
    import torch

    x = torch.zeros(2, hidden, dtype=torch.bfloat16, device=device)
    x[:, rank::world_size] = 1.0
    local_cols = int((x[0] == 1).sum().item())
    y = _all_reduce_sum(group, x)
    all_ones = bool(torch.equal(y, torch.ones_like(y)))
    peer_cols = int((y[0] == 1).sum().item()) - local_cols
    expected = hidden - local_cols
    return {
        "peer_columns": peer_cols,
        "expected_peer_columns": expected,
        "local_columns": local_cols,
        "reduced_is_all_ones": all_ones,
        "ok": all_ones and peer_cols == expected,
    }


def collective_budget_probe(group, model, cache, plens: list, cur: list,
                            g: int, bps: int, device: str,
                            num_layers: int) -> dict:
    """Count the collectives one decode step actually issues.

    Plan §"The layer as two glue points": ``2·L + 1`` all-reduces (o_proj +
    down_proj per layer, plus the vocab-parallel embed) and 1 logits
    all-gather per token step — **57 + 1 at 28 layers**. Counted as a DELTA so
    the probes above do not pollute it. Asserted at world=1 too: rule 2 says
    the same call sites run there with degenerate collectives, so a
    world-dependent count is a rule-2 violation, not a saving.
    """
    import torch

    ar0, ag0 = _collective_counts(group)
    logits = _decode_step(model, cache, plens, cur, g, bps, device)
    torch.cuda.synchronize()
    ar1, ag1 = _collective_counts(group)
    exp_ar = AR_PER_LAYER * num_layers + AR_EMBED
    got_ar, got_ag = ar1 - ar0, ag1 - ag0
    return {
        "num_layers": num_layers,
        "all_reduces_per_step": got_ar,
        "all_gathers_per_step": got_ag,
        "expected_all_reduces": exp_ar,
        "expected_all_gathers": AG_PER_STEP,
        "plan_figure_57": exp_ar == PLAN_ALL_REDUCES_PER_STEP,
        "logits_width": int(logits.shape[-1]),
        "ok": got_ar == exp_ar and got_ag == AG_PER_STEP,
    }


# ----------------------------------------------------------------------
# Gate (EP/GLM-5.2 semantics).
# ----------------------------------------------------------------------
def _compare_run_pairs(ref: dict, got: dict) -> dict:
    """Compare two decode runs ({idx: {tokens, logits}}). Gate: cos >= 0.999
    POOLED over positions 1..T-1 across all prompts AND argmax agreement at
    ALL positions; pos-0 cos informational.

    ``min_top2_gap_informational`` is the smallest reference top-2 logit gap
    over the compared positions: an argmax disagreement with a tiny gap is a
    near-tie coin flip under a changed reduction order, not a broken shard.
    """
    import torch

    import torch.nn.functional as F

    assert sorted(ref.keys()) == sorted(got.keys()), (
        f"prompt sets differ: {sorted(ref.keys())} vs {sorted(got.keys())}")
    per_prompt = []
    ref_tail, got_tail = [], []
    ref_pos0, got_pos0 = [], []
    agree = 0
    total = 0
    for idx in sorted(ref.keys()):
        r = ref[idx]["logits"]
        g = got[idx]["logits"]
        assert r.shape == g.shape, f"prompt {idx}: logits shape {r.shape} vs {g.shape}"
        t = r.shape[0]
        cos0 = F.cosine_similarity(
            r[:1].reshape(1, -1), g[:1].reshape(1, -1), dim=-1).item()
        # cos is recomputed below over the comparable prefix only; a full-length
        # value would fold in positions generated from a different prefix.
        cos = None
        r_a, g_a = r.argmax(-1), g.argmax(-1)
        top2 = r.topk(2, dim=-1).values
        gaps = (top2[:, 0] - top2[:, 1])
        gap = float(gaps.min().item())
        # The tie can sit on EITHER side: TP=1 and TP=N sum partials in
        # different orders, so whichever run lands exactly on the tie is the
        # one whose top-2 gap collapses to zero. Keying only on the reference
        # misses the case where the candidate is the tied one.
        top2_g = g.topk(2, dim=-1).values
        gaps_g = (top2_g[:, 0] - top2_g[:, 1])

        # Tie-tolerant scoring (the EP T4 discipline, plan §Parity rig gate).
        # At a position where the reference's top-2 logits are EXACTLY equal in
        # bf16, argmax is a coin flip that any change in reduction order may
        # call differently — TP=N sums partials in a different order than TP=1
        # by construction (composition rule 1), so such a position carries no
        # information about correctness. It is excused, and because the two
        # runs then continue from DIFFERENT prefixes, every later position is
        # computed on inputs that are no longer comparable and is excluded
        # rather than counted as a failure ("scored pre-cascade").
        disagree = (r_a != g_a)
        exact_tie = (gaps == 0) | (gaps_g == 0)
        tie_excused = [i for i in range(t) if bool(disagree[i]) and bool(exact_tie[i])]
        first_cascade = min(tie_excused) + 1 if tie_excused else t
        real_disagree = [i for i in range(first_cascade)
                         if bool(disagree[i]) and not bool(exact_tie[i])]
        scored = first_cascade                       # positions still comparable
        p_agree = scored - len(real_disagree)
        agree += p_agree
        total += scored
        if t > 1:
            hi = max(first_cascade, 1)
            ref_tail.append(r[1:hi].reshape(-1))
            got_tail.append(g[1:hi].reshape(-1))
        ref_pos0.append(r[0])
        got_pos0.append(g[0])
        if first_cascade > 1:
            cos = F.cosine_similarity(
                r[1:first_cascade].reshape(1, -1),
                g[1:first_cascade].reshape(1, -1), dim=-1).item()
        else:
            cos = cos0
        per_prompt.append({
            "prompt_idx": int(idx),
            "tokens_ref": ref[idx]["tokens"],
            "tokens_got": got[idx]["tokens"],
            "cos": round(cos, 6),
            "pos0_cos_informational": round(cos0, 6),
            "max_abs": round(float((r - g).abs().max().item()), 6),
            "min_top2_gap_informational": round(gap, 6),
            "min_top2_gap_candidate_informational": round(float(gaps_g.min().item()), 6),
            "argmax_agree": f"{p_agree}/{scored}",
            "positions_scored": scored,
            "positions_total": t,
            "tie_excused_positions": tie_excused,
            "cascade_excluded_after": (first_cascade if first_cascade < t else None),
            "real_disagreements": real_disagree,
            "token_exact": ref[idx]["tokens"] == got[idx]["tokens"],
            "pass": bool(cos >= COS_THRESHOLD and not real_disagree),
        })
    pos0_cos = F.cosine_similarity(
        torch.stack(ref_pos0).reshape(1, -1),
        torch.stack(got_pos0).reshape(1, -1), dim=-1).item()
    if ref_tail:
        # Gate leg: cos pooled over positions 1..T-1 across ALL prompts.
        pooled_cos = F.cosine_similarity(
            torch.cat(ref_tail).unsqueeze(0),
            torch.cat(got_tail).unsqueeze(0), dim=-1).item()
        threshold_positions = "1..T-1"
    else:
        # Degenerate single-position run: gate on what exists (GLM rule).
        pooled_cos = pos0_cos
        threshold_positions = "all"
    n_tie = sum(len(p["tie_excused_positions"]) for p in per_prompt)
    n_excluded = sum(p["positions_total"] - p["positions_scored"] for p in per_prompt)
    verdict = ("PASS" if (pooled_cos >= COS_THRESHOLD and agree == total)
               else "FAIL")
    return {
        "cos": round(pooled_cos, 6),
        "pos0_cos_informational": round(pos0_cos, 6),
        "argmax_agree": f"{agree}/{total}",
        "token_exact": all(p["token_exact"] for p in per_prompt),
        "per_prompt": per_prompt,
        "threshold": COS_THRESHOLD,
        "threshold_positions": threshold_positions,
        "tie_excused_positions_total": n_tie,
        "cascade_excluded_positions_total": n_excluded,
        "scoring": ("tie-tolerant: an argmax flip at an EXACT bf16 top-2 tie in "
                    "the reference is excused and the positions after it are "
                    "excluded as incomparable (different prefix). Both counts "
                    "are reported so the relaxation is never silent."),
        "verdict": verdict,
    }


def _cross_rank_check(rank_runs: dict) -> dict:
    """Every rank must produce identical sampled token ids (and, post-
    all-gather, identical logits). TP replicates the batch, so rank r's output
    is not a shard of the answer — it IS the answer."""
    import torch

    ranks = sorted(rank_runs.keys())
    base = rank_runs[ranks[0]]
    tokens_identical = True
    bitwise = True
    max_abs = 0.0
    for r in ranks[1:]:
        other = rank_runs[r]
        for idx in sorted(base.keys()):
            tokens_identical &= base[idx]["tokens"] == other[idx]["tokens"]
            a, b = base[idx]["logits"], other[idx]["logits"]
            bitwise &= bool(torch.equal(a, b))
            max_abs = max(max_abs, float((a - b).abs().max().item()))
    return {
        "ranks": ranks,
        "tokens_identical": bool(tokens_identical),
        "logits_bitwise_equal": bool(bitwise),
        "logits_max_abs": round(max_abs, 6),
        "ok": bool(tokens_identical),
    }


# ----------------------------------------------------------------------
# World=2 worker (spawned child; top-level for pickling).
# ----------------------------------------------------------------------
def _rank_worker(rank: int, world_size: int, model_path: str,
                 id_lists: list, n_tokens: int, out_dir: str,
                 run_id: str) -> None:
    import torch

    torch.cuda.set_device(rank)
    # torchrun-compatible contract: the parent supplies MASTER_ADDR/MASTER_PORT
    # and each child owns its RANK/WORLD_SIZE/LOCAL_RANK.
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["TND_TP_WORLD_SIZE"] = str(world_size)
    os.environ["TND_TP_RANK"] = str(rank)
    device = "cuda"

    def barrier(tag: str) -> None:
        _file_barrier(out_dir, f"{run_id}-{tag}", rank, world_size)

    model, cfg = _load_model_for_tp(model_path, rank, world_size, device)
    hidden = cfg.hidden_size
    group = _make_tp_group(world_size, rank, hidden)
    n_attached = attach_tp_group(model, group)

    plens = [len(e) for e in id_lists]
    bps = (max(plens) + n_tokens + _PAGE - 1) // _PAGE
    n_assigned = len(id_lists) * bps
    cache = _build_cache(cfg, model, len(id_lists), bps, device)

    snapshot = _kv_snapshot(cache, n_assigned)
    barrier("pre-decode")
    results = greedy_decode(model, cache, id_lists, n_tokens, device)
    kv_report = _kv_check(cache, n_assigned,
                          _written_slots(plens, bps, n_tokens), snapshot)
    assert kv_report["ok"], f"rank {rank}: KV invariant failed: {kv_report}"

    # One more decode step, counted: all ranks run the identical sequence, so
    # the collectives stay matched without further barriers.
    barrier("pre-count")
    counts = collective_budget_probe(
        group, model, cache, plens, [r["tokens"][-1] for r in results.values()],
        n_tokens, bps, device, cfg.num_hidden_layers)
    assert counts["ok"], f"rank {rank}: collective budget: {counts}"

    barrier("pre-peer-probe")
    peer = peer_byte_probe(group, world_size, rank, hidden, device)
    assert peer["ok"], f"rank {rank}: no peer bytes crossed (Law 4): {peer}"

    torch.save(results, os.path.join(out_dir, f"rank{rank}.pt"))
    report = {
        "rank": rank,
        "attached_modules_informational": n_attached,
        "kv_invariants": kv_report,
        "collectives": counts,
        "peer_byte_probe": peer,
        "vocab_width": {
            "got": counts["logits_width"],
            "expected": int(cfg.vocab_size),
            "ok": counts["logits_width"] == int(cfg.vocab_size),
        },
    }
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(report, f)


# ----------------------------------------------------------------------
# Orchestration.
# ----------------------------------------------------------------------
def run_parity(model_path: str, out_dir: str, n_tokens: int = 16,
               world_size: int = 2, device: str = "cuda") -> dict:
    """Phase-0 T5 gate: TP=world vs TP=1 (same code path) + TP=1 vs pre-TP
    (third reference). Returns the summary dict the CLI prints as one JSON
    line and the tests assert on."""
    import gc
    import uuid

    import torch
    from transformers import AutoTokenizer

    os.makedirs(out_dir, exist_ok=True)
    prompts = list(DEFAULT_PROMPTS)

    print(f"phase A: world=1 baseline through the SAME TP code path "
          f"(device={device}) ...", file=sys.stderr)
    model, cfg = _load_model_for_tp(model_path, 0, 1, device)
    hidden = cfg.hidden_size
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    # Ragged, replicated, NEVER padded — every rank runs this identical batch.
    id_lists = [tokenizer(p, return_tensors="pt").input_ids[0].tolist()
                for p in prompts]
    plens = [len(e) for e in id_lists]
    bps = (max(plens) + n_tokens + _PAGE - 1) // _PAGE
    n_assigned = len(prompts) * bps

    group1 = _make_tp_group(1, 0, hidden)
    n_attached = attach_tp_group(model, group1)

    cache = _build_cache(cfg, model, len(prompts), bps, device)
    snapshot = _kv_snapshot(cache, n_assigned)
    tp1 = greedy_decode(model, cache, id_lists, n_tokens, device)
    kv_tp1 = _kv_check(cache, n_assigned,
                       _written_slots(plens, bps, n_tokens), snapshot)
    assert kv_tp1["ok"], f"world=1 TP-path KV invariant failed: {kv_tp1}"

    counts_tp1 = collective_budget_probe(
        group1, model, cache, plens, [r["tokens"][-1] for r in tp1.values()],
        n_tokens, bps, device, cfg.num_hidden_layers)
    peer_tp1 = peer_byte_probe(group1, 1, 0, hidden, device)

    print("phase A: pre-TP reference (group detached) ...", file=sys.stderr)
    attach_tp_group(model, None)
    cache2 = _build_cache(cfg, model, len(prompts), bps, device)
    pretp = greedy_decode(model, cache2, id_lists, n_tokens, device)

    del cache, cache2, model
    # Drop the world=1 group (and any communicator it holds) before the spawn.
    group1 = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gate_tp1_vs_pretp = _compare_run_pairs(
        {i: tp1[i] for i in range(len(prompts))},
        {i: pretp[i] for i in range(len(prompts))})

    gate_tp2_vs_tp1 = None
    cross_rank = None
    rank_reports = {}
    if world_size > 1:
        print(f"phase B: world={world_size} spawn (replicated batch, "
              f"{len(prompts)} prompts/rank) ...", file=sys.stderr)
        base = _free_port_family()
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(base)
        os.environ["TND_TP_NCCL_PORT"] = str(base + 3)
        os.environ["TND_TP_BATCH_PORT"] = str(base + 4)
        run_id = uuid.uuid4().hex[:12]
        torch.multiprocessing.spawn(
            _rank_worker,
            args=(world_size, model_path, id_lists, n_tokens, out_dir, run_id),
            nprocs=world_size,
            join=True,
        )
        rank_runs = {}
        for r in range(world_size):
            rank_runs[r] = torch.load(os.path.join(out_dir, f"rank{r}.pt"),
                                      map_location="cpu", weights_only=False)
            with open(os.path.join(out_dir, f"rank{r}.json")) as f:
                rank_reports[str(r)] = json.load(f)
        ref = {i: tp1[i] for i in range(len(prompts))}
        gate_tp2_vs_tp1 = _compare_run_pairs(ref, rank_runs[0])
        cross_rank = _cross_rank_check(rank_runs)

    vocab_ok_tp1 = counts_tp1["logits_width"] == int(cfg.vocab_size)
    components = {
        # TP=1 through the TP ops must be BITWISE the pre-TP model (world=1
        # collectives are local no-ops) — token-exactness is the plan's T3/T5
        # wording and is strictly stronger than the cos gate.
        "tp1_vs_pretp_token_exact": gate_tp1_vs_pretp["token_exact"],
        "tp1_vs_pretp_gate": gate_tp1_vs_pretp["verdict"] == "PASS",
        "kv_tp1": kv_tp1["ok"],
        "collectives_tp1": counts_tp1["ok"],
        "peer_bytes_tp1": peer_tp1["ok"],
        "vocab_width_tp1": vocab_ok_tp1,
    }
    if gate_tp2_vs_tp1 is not None:
        components["tp2_vs_tp1"] = gate_tp2_vs_tp1["verdict"] == "PASS"
        components["cross_rank_tokens"] = cross_rank["ok"]
        components["kv_ranks"] = all(
            rep["kv_invariants"]["ok"] for rep in rank_reports.values())
        components["collectives_ranks"] = all(
            rep["collectives"]["ok"] for rep in rank_reports.values())
        components["peer_bytes_ranks"] = all(
            rep["peer_byte_probe"]["ok"] for rep in rank_reports.values())
        components["vocab_width_ranks"] = all(
            rep["vocab_width"]["ok"] for rep in rank_reports.values())
    verdict = "PASS" if all(components.values()) else "FAIL"

    return {
        "rig": "tp_phase0_parity_qwen",
        "task": "T5",
        "repo": HF_REPO,
        "weights": model_path,
        "world_size": world_size,
        "tokens": n_tokens,
        "prompts": prompts,
        "prompt_token_lens": plens,
        "model_dims": {
            "num_hidden_layers": int(cfg.num_hidden_layers),
            "hidden_size": int(cfg.hidden_size),
            "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(
                getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)),
            "intermediate_size": int(cfg.intermediate_size),
            "vocab_size": int(cfg.vocab_size),
        },
        "attached_modules_tp1_informational": n_attached,
        "tp2_vs_tp1": gate_tp2_vs_tp1,
        "tp1_vs_pretp": gate_tp1_vs_pretp,
        "cross_rank": cross_rank,
        "kv_invariants_tp1": kv_tp1,
        "collectives_tp1": counts_tp1,
        "peer_byte_probe_tp1": peer_tp1,
        "rank_reports": rank_reports,
        "components": components,
        "threshold": COS_THRESHOLD,
        "threshold_positions": "1..T-1",
        "assumptions": _ASSUMPTIONS,
        "verdict": verdict,
    }


# ----------------------------------------------------------------------
# Pytest.
# ----------------------------------------------------------------------
class TestTpParityGateMath(unittest.TestCase):
    """Synthetic gate-math checks — run on any host (no CUDA, no weights)."""

    def _run(self, t: int, v: int, seed: int = 0):
        import torch

        g = torch.Generator().manual_seed(seed)
        ref = {0: {"tokens": [1] * t,
                   "logits": torch.randn(t, v, generator=g)}}
        return ref, g

    def test_identical_runs_pass(self):
        ref, _g = self._run(8, 64)
        got = {0: {"tokens": list(ref[0]["tokens"]),
                   "logits": ref[0]["logits"].clone()}}
        gate = _compare_run_pairs(ref, got)
        self.assertEqual(gate["verdict"], "PASS")
        self.assertEqual(gate["argmax_agree"], "8/8")
        self.assertEqual(gate["threshold_positions"], "1..T-1")
        self.assertTrue(gate["token_exact"])
        self.assertGreaterEqual(gate["cos"], 0.999999)

    def test_tail_noise_fails_cos(self):
        import torch

        ref, g = self._run(8, 64)
        noisy = ref[0]["logits"].clone()
        noisy[1:] += torch.randn(7, 64, generator=g) * 5.0
        got = {0: {"tokens": list(ref[0]["tokens"]), "logits": noisy}}
        gate = _compare_run_pairs(ref, got)
        self.assertLess(gate["cos"], COS_THRESHOLD)
        self.assertEqual(gate["verdict"], "FAIL")

    def test_argmax_flip_fails(self):
        ref, _g = self._run(8, 64)
        flipped = ref[0]["logits"].clone()
        row = flipped[3]
        top = int(row.argmax())
        other = (top + 1) % row.shape[0]
        row[other] = row[top] + 1.0
        got = {0: {"tokens": list(ref[0]["tokens"]), "logits": flipped}}
        gate = _compare_run_pairs(ref, got)
        self.assertEqual(gate["argmax_agree"], "7/8")
        self.assertEqual(gate["verdict"], "FAIL")

    def test_single_position_degenerate(self):
        ref, _g = self._run(1, 64)
        got = {0: {"tokens": list(ref[0]["tokens"]),
                   "logits": ref[0]["logits"].clone()}}
        gate = _compare_run_pairs(ref, got)
        self.assertEqual(gate["threshold_positions"], "all")
        self.assertEqual(gate["verdict"], "PASS")

    def test_token_divergence_is_reported(self):
        ref, _g = self._run(4, 32)
        got = {0: {"tokens": [9, 9, 9, 9],
                   "logits": ref[0]["logits"].clone()}}
        gate = _compare_run_pairs(ref, got)
        # Logits identical -> cos/argmax pass; the token lists still differ,
        # which is what the TP=1-vs-pre-TP leg gates on.
        self.assertEqual(gate["verdict"], "PASS")
        self.assertFalse(gate["token_exact"])

    def test_cross_rank_detects_token_divergence(self):
        import torch

        base = {0: {"tokens": [1, 2], "logits": torch.zeros(2, 8)}}
        same = {0: {"tokens": [1, 2], "logits": torch.zeros(2, 8)}}
        other = {0: {"tokens": [1, 3], "logits": torch.zeros(2, 8)}}
        self.assertTrue(_cross_rank_check({0: base, 1: same})["ok"])
        self.assertFalse(_cross_rank_check({0: base, 1: other})["ok"])

    def _patch_all_reduce(self, fn):
        from unittest.mock import patch

        p = patch.object(sys.modules[__name__], "_all_reduce_sum", fn)
        p.start()
        self.addCleanup(p.stop)

    def test_peer_byte_probe_sees_the_peer_stripe(self):
        """A truthful world=2 reduce: the peer's complementary stripe arrives,
        so the reduced tensor is all-ones and the peer-column count matches."""
        import torch

        def real_reduce(_group, x):  # rank 0's view: rank 1 owns cols 1::2
            peer = torch.zeros_like(x)
            peer[:, 1::2] = 1.0
            return x + peer

        self._patch_all_reduce(real_reduce)
        probe = peer_byte_probe(None, 2, 0, 8, "cpu")
        self.assertTrue(probe["ok"], probe)
        self.assertEqual(probe["peer_columns"], 4)
        self.assertEqual(probe["expected_peer_columns"], 4)
        self.assertTrue(probe["reduced_is_all_ones"])

    def test_peer_byte_probe_catches_a_mock_wire(self):
        """Law 4: a wire that returns the rank's own partial (mock, or a
        reduce over the wrong communicator) leaves the peer columns at zero."""
        self._patch_all_reduce(lambda _group, x: x)
        probe = peer_byte_probe(None, 2, 0, 8, "cpu")
        self.assertFalse(probe["ok"], probe)
        self.assertEqual(probe["peer_columns"], 0)
        self.assertFalse(probe["reduced_is_all_ones"])

    def test_peer_byte_probe_world1_is_degenerate_pass(self):
        """world=1 owns every column, so the local no-op is already all-ones
        and there is no peer to expect (the same call site, rule 2)."""
        self._patch_all_reduce(lambda _group, x: x)
        probe = peer_byte_probe(None, 1, 0, 8, "cpu")
        self.assertTrue(probe["ok"], probe)
        self.assertEqual(probe["expected_peer_columns"], 0)

    def test_plan_collective_figure(self):
        # The plan's gate figure, derived not asserted: 2 per layer + 1 embed.
        self.assertEqual(AR_PER_LAYER * PLAN_LAYERS + AR_EMBED, 57)
        self.assertEqual(PLAN_ALL_REDUCES_PER_STEP, 57)
        self.assertEqual(AG_PER_STEP, 1)

    def test_port_family_is_free_and_clear_of_ep(self):
        import socket

        base = _free_port_family()
        held = []
        try:
            for off in _TP_PORT_OFFSETS:
                s = socket.socket()
                s.bind(("127.0.0.1", base + off))
                held.append(s)
        finally:
            for s in held:
                s.close()
        self.assertEqual(len(held), 3)
        # EP owns +1 (NCCL bootstrap) and +2 (convoy); TP takes +3/+4.
        self.assertNotIn(1, _TP_PORT_OFFSETS)
        self.assertNotIn(2, _TP_PORT_OFFSETS)


@unittest.skipUnless(_OK, _SKIP)
@unittest.skipUnless(_WEIGHTS_PATH is not None, _WEIGHTS_DETAIL)
class TestTpParityWorld1(unittest.TestCase):
    """TP=1 degenerate self-check on one GPU: the SAME TP code path must be
    token-exact with the pre-TP path (composition rules 1+2), with the KV
    invariants, the collective budget and the Law-4 probe."""

    def test_world1_tp_vs_pretp(self):
        import tempfile

        with tempfile.TemporaryDirectory(prefix="tp-parity-w1-") as out_dir:
            summary = run_parity(_WEIGHTS_PATH, out_dir, n_tokens=8,
                                 world_size=1)
        self.assertEqual(
            summary["verdict"], "PASS",
            f"components: {summary['components']}; "
            f"tp1_vs_pretp cos {summary['tp1_vs_pretp']['cos']:.6f} "
            f"argmax {summary['tp1_vs_pretp']['argmax_agree']}; "
            f"collectives {summary['collectives_tp1']}",
        )


@unittest.skipUnless(_OK, _SKIP)
@unittest.skipUnless(_WEIGHTS_PATH is not None, _WEIGHTS_DETAIL)
@unittest.skipUnless(_SEAM_OK, _SEAM_SKIP)
class TestTpParityWorld2(unittest.TestCase):
    """The Phase-0 T5 gate: TP=2 on 2 GPUs vs the TP=1 baseline."""

    def test_world2_parity(self):
        import tempfile

        import torch

        if torch.cuda.device_count() < 2:
            self.skipTest("TP=2 rig needs 2 GPUs (a2-highgpu-2g)")
        with tempfile.TemporaryDirectory(prefix="tp-parity-w2-") as out_dir:
            summary = run_parity(_WEIGHTS_PATH, out_dir, n_tokens=8,
                                 world_size=2)
        self.assertEqual(
            summary["verdict"], "PASS",
            f"components: {summary['components']}; "
            f"tp2_vs_tp1 cos {summary['tp2_vs_tp1']['cos']:.6f} "
            f"argmax {summary['tp2_vs_tp1']['argmax_agree']}; "
            f"cross_rank {summary['cross_rank']}",
        )


# ----------------------------------------------------------------------
# CLI.
# ----------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None,
                   help="output dir for rank artifacts + JSON (default: temp dir)")
    p.add_argument("--tokens", type=int, default=16,
                   help="greedy-decode positions per prompt (default 16)")
    p.add_argument("--world-size", type=int, default=2, choices=(1, 2),
                   help="TP world size (default 2; 1 = degenerate self-check)")
    p.add_argument("--model", default=None,
                   help=f"weights path (default: ${PATH_ENV}, then the local HF "
                        f"cache for {HF_REPO}, then a snapshot download)")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    if args.tokens < 1:
        raise SystemExit("--tokens must be >= 1")

    model_path = args.model or os.environ.get(PATH_ENV)
    if model_path is None:
        located, detail = _locate_weights()
        if located is None:
            print(f"weights not local ({detail}); downloading {HF_REPO} ...",
                  file=sys.stderr)
            from huggingface_hub import snapshot_download
            model_path = snapshot_download(HF_REPO)
        else:
            model_path = located
    missing = _missing_weight_files(model_path)
    if missing:
        raise SystemExit(f"weights at {model_path} are incomplete: {missing[:5]}")

    out_dir = args.out
    if out_dir is None:
        import tempfile

        out_dir = tempfile.mkdtemp(prefix="tp-parity-")
    print(f"weights={model_path} out={out_dir} world={args.world_size} "
          f"tokens={args.tokens}", file=sys.stderr)

    summary = run_parity(model_path, out_dir, n_tokens=args.tokens,
                         world_size=args.world_size)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    def _line(gate):
        if gate is None:
            return "n/a"
        return (f"cos({gate['threshold_positions']})={gate['cos']:.6f} "
                f"argmax={gate['argmax_agree']} "
                f"pos0={gate['pos0_cos_informational']:.6f} "
                f"token_exact={gate['token_exact']} -> {gate['verdict']}")

    print(f"tp2_vs_tp1:   {_line(summary['tp2_vs_tp1'])}", file=sys.stderr)
    print(f"tp1_vs_pretp: {_line(summary['tp1_vs_pretp'])}", file=sys.stderr)
    print(f"collectives:  {summary['collectives_tp1']['all_reduces_per_step']} "
          f"all-reduce + {summary['collectives_tp1']['all_gathers_per_step']} "
          f"all-gather per step "
          f"(expected {summary['collectives_tp1']['expected_all_reduces']} + "
          f"{AG_PER_STEP})", file=sys.stderr)
    print(f"cross_rank:   {summary['cross_rank']}", file=sys.stderr)
    print(f"components:   {summary['components']}", file=sys.stderr)
    print(f"verdict: {summary['verdict']} (threshold {COS_THRESHOLD}, "
          f"positions 1..T-1)", file=sys.stderr)
    print(json.dumps(summary))
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
