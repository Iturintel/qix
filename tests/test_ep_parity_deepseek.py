"""EP Phase 0 — DeepSeek-V2-Lite EP=2 vs EP=1 parity rig (T5/T6/T7).

Dual-use pytest module + CLI with a single-line JSON summary, mirroring the
shape of ``tests/test_glm52_moe_slice_parity_realweights.py`` (``run_parity``
+ gate block + ``grep '^{'``-able JSON). This is the Phase-0 acceptance rig of
the EP phase 0 dispatcher design:

- **T5 (eager parity)**: launch 2 processes (torchrun-compatible env:
  MASTER_ADDR/MASTER_PORT from the parent, RANK/WORLD_SIZE/LOCAL_RANK in each
  child), real DeepSeek-V2-Lite weights (env ``DS_V2LITE_PATH`` or HF id
  ``deepseek-ai/DeepSeek-V2-Lite``, bf16), a fixed prompt set split across
  ranks (DP halves), greedy decode for T tokens. Baseline: the SAME EP code
  path at world=1 on one GPU; third reference: the pre-EP fused path (no
  dispatcher attached — plan composition rule 2).
- **T6 (graph capture)**: CUDA-graph capture green at every rig bucket on
  both ranks (``CUDAGraphRunner.capture_all`` over the v48-proven bucket
  set), replay == eager — asserted token-exact per bucket, which is strictly
  stronger than the gate's argmax leg; the cos leg for the graphed kernels is
  covered bitwise by ``tests/test_ep_loopback.py``'s capture cases.
- **T7 (rig finalization)**: this file, the JSON summary, the zero-Python
  profile evidence (torch.profiler over the bare captured-graph replay AND
  over direct dispatch/combine calls: zero ``aten::item`` / zero DtoH memcpy
  — HtoD populate copies are the existing runner behavior and are allowed,
  as is the FlashInfer ``plan()`` host-sync in the ``runner.run`` wrapper,
  which runs outside the captured region by design; it is recorded as
  ``runner_run_wrapper_informational``), and the all-to-all latency curve
  recorded per bucket for Phase 1.

Gate (identical semantics to the GLM-5.2 review): **cos >= 0.999 pooled over
positions 1..T-1 AND argmax agreement at ALL positions; position-0 cos is
informational** (``threshold_positions: "1..T-1"``). Positions here are
GENERATION positions: position 0 is the prefill last-row logits (produces the
first generated token), positions 1..T-1 are the decode-step logits. Expected
residual EP=2 vs EP=1: near-bitwise — per-(token,slot) GEMM rows are
packet-composition-independent; only the combine scatter-add order and the
batch-size-dependent Triton tile config differ from the single-GPU run.

Also asserted (plan composition rules): bytes actually cross ranks (no mock —
a synthetic rank-pattern dispatch probe per rank, Law 4), KV-cache invariants
per rank (slots outside the assigned blocks bitwise untouched; written latent
rows finite), dispatcher engagement (every ``DeepseekMoE`` carries the
dispatcher; ``tnd_ep`` telemetry when the op exists), and E % N == 0.

**As a CLI** (the mode to run on the 2× A100-40 box; downloads the weights
via ``huggingface_hub.snapshot_download`` when not found locally)::

    python tests/test_ep_parity_deepseek.py --out /tmp/ep-parity --tokens 16 --world-size 2
    python tests/test_ep_parity_deepseek.py --world-size 1 --eager-only   # degenerate self-check

**As pytest**::

    pytest tests/test_ep_parity_deepseek.py -q

- ``TestEpParityGateMath`` runs anywhere (synthetic gate-math unit tests).
- ``TestEpParityWorld1`` is gated on CUDA + real weights present locally +
  the ``tnd_ep`` op library + FlashInfer MLA; it never downloads.
- ``TestEpParityWorld2`` additionally needs 2 GPUs and the T4 loader EP seam
  (env-deduced sharding: ``TND_EP_WORLD_SIZE``/``TND_EP_RANK`` →
  ``tnd.config.ep_expert_shard``).

Known seams (verified against the sibling-task implementations —
``csrc/distributed/ep_dispatcher.{h,cpp}``, ``ep_torch_bindings.cpp``,
``python/tnd/_ep_ops.py``, ``python/tnd/config.py:ep_expert_shard``): op
calls go through the ``tnd._ep_ops`` seam (both holder methods and free ops
are registered); the sharded load is deduced from env
``TND_EP_WORLD_SIZE``/``TND_EP_RANK``; the attach hook is the model-level
``attach_ep_dispatcher``. Remaining VM-validation items are listed in the
JSON ``assumptions``.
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

HF_REPO = "deepseek-ai/DeepSeek-V2-Lite"
PATH_ENV = "DS_V2LITE_PATH"
COS_THRESHOLD = 0.999
# Fixed prompt set (plan: "split a fixed prompt set across ranks"). Even
# count so DP halves are equal at world=2. All four prompts tokenize to the
# SAME length (8) with the DeepSeek-V2-Lite tokenizer, so the LOCKSTEP-M
# invariant (ep_dispatcher.h: equal prefill row count M on every rank) holds
# WITHOUT padding. ``tokenize_padded`` remains as a safety net; do not let it
# engage for the default set — pad tokens appended after the prompt produce
# junk near-tie last-row distributions (top-2 gaps ~0.03, below the fused-vs-
# slots bf16 noise floor), and greedy feedback then amplifies an argmax
# coin-flip into a spurious gate failure (proven on VM: prompt "Write a
# haiku..." padded to 13 flipped fused-path argmax 185->549 at decode pos 1).
DEFAULT_PROMPTS = [
    "List the first five prime numbers now.",
    "Name the four seasons of the year.",
    "List the first ten letters of alphabet.",
    "Count from one to ten in Spanish.",
]
# Dispatcher capacity (max_tokens): covers prefill rows (sum of prompt lens)
# and every graph bucket on all ranks alike — the capacity-fixed carrier must
# be IDENTICAL on every rank (C = max_tokens * top_k slots per peer).
MAX_TOKENS_CAPACITY = 128
GRAPH_BUCKETS = (1, 2, 4, 8)
_PAGE = 16

_ASSUMPTIONS = [
    "verified seams (read on this branch): tnd._ep_ops op surface, "
    "TND_EP_WORLD_SIZE/TND_EP_RANK sharded load, model-level "
    "attach_ep_dispatcher, wire layout [N*M] + E_loc padding sentinel, "
    "non-owning recv views (valid until next dispatch)",
    "LOCKSTEP-M: rig pads prompts to a common tokenized length and uses "
    "fixed 5-token graph probes so every rank's per-step M matches",
    "VM validation still required: NCCL graph capture at every bucket on "
    "real A100s, multi-bucket probes on the shared probe cache, and the "
    "zero-Python profile counters on the replayed decode step",
    "engagement telemetry: the C++ emits a [TND-ENGAGE] stderr line on "
    "first dispatch (no tnd_ep.engagement_counts tensor op yet) — the rig's "
    "hard engagement proof is the per-rank peer-byte probe + attach count",
]


# ----------------------------------------------------------------------
# Capabilities / weight location (no network in the pytest path).
# ----------------------------------------------------------------------
def _load_ep_library() -> tuple[bool, str]:
    import glob

    import torch

    for pat in ("libtnd_ep*.so", "libtnd_paged_cuda*.so"):
        for so in sorted(glob.glob(os.path.join(_BUILD_DIR, pat))):
            try:
                torch.ops.load_library(so)
            except Exception:  # noqa: BLE001 — wrong arch/stale build
                pass
    try:
        from tnd import _ep_ops
        if _ep_ops.dispatcher_available():
            return True, ""
        return False, "torch.classes.tnd_ep.EpDispatcher not registered"
    except Exception as e:  # noqa: BLE001
        return False, (
            f"tnd._ep_ops unavailable: {e}; "
            "build with -DTND_ENABLE_EP=ON (T1)"
        )


def _capabilities() -> tuple[bool, str]:
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA"
        ok, why = _load_ep_library()
        if not ok:
            return ok, why
        import tnd.model_loader  # noqa: F401
        import tnd.models.deepseek  # noqa: F401
        from tnd.flashinfer_attention import mla_available
        if not mla_available():
            return False, "flashinfer.mla unavailable"
        from tnd.cuda_graph import CUDAGraphRunner  # noqa: F401
        from tnd.kv_cache import MLAPagedKVCache  # noqa: F401
        from transformers import AutoTokenizer  # noqa: F401
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"setup error: {e}"


def _loader_ep_seam() -> tuple[bool, str]:
    """T4 sharded-load seam: ``tnd.config.ep_expert_shard`` deduces the shard
    from env ``TND_EP_WORLD_SIZE`` / ``TND_EP_RANK`` and the loader's
    ``_ep_expert_shard_for_loader`` routes expert keys through it."""
    try:
        from tnd.config import ep_expert_shard  # noqa: F401
        from tnd.model_loader import _ep_expert_shard_for_loader  # noqa: F401
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, (
            f"T4 sharded load not found (tnd.config.ep_expert_shard / "
            f"model_loader._ep_expert_shard_for_loader): {e}; "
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
_SEAM_OK, _SEAM_SKIP = _loader_ep_seam() if _OK else (False, _SKIP)


# ----------------------------------------------------------------------
# EP op shims — thin wrappers over the sanctioned seam ``tnd._ep_ops`` (it
# resolves the holder-method vs free-op convention once; both are registered
# by csrc/distributed/ep_torch_bindings.cpp).
# ----------------------------------------------------------------------
def _make_dispatcher(world_size: int, rank: int, n_experts: int, top_k: int,
                     hidden: int, max_tokens: int):
    from tnd import _ep_ops

    return _ep_ops.make_ep_dispatcher(
        world_size, rank, n_experts, top_k, hidden, max_tokens)


def _ep_dispatch(dispatcher, hidden, topk_ids, topk_w):
    from tnd import _ep_ops

    return _ep_ops.ep_dispatch(dispatcher, hidden, topk_ids, topk_w)


def _ep_combine(dispatcher, packet_out):
    from tnd import _ep_ops

    return _ep_ops.ep_combine(dispatcher, packet_out)


def attach_ep_dispatcher(model, dispatcher) -> int:
    """Attach the dispatcher to every sparse MoE layer (the plan's post-load
    walk). Prefers the model-level ``attach_ep_dispatcher`` hook that T4 adds
    to ``TndDeepseekV2ForCausalLM`` (it walks the layers, skipping dense
    MLPs); falls back to walking ``DeepseekMoE`` modules directly. Passing
    None detaches — how the pre-EP reference run is reached (plan composition
    rule 2: only by NOT attaching, never a runtime branch). Returns the
    number of MoE layers carrying the dispatcher."""
    from tnd.models.deepseek import DeepseekMoE

    hook = getattr(model, "attach_ep_dispatcher", None)
    if callable(hook):
        hook(dispatcher)
    else:
        for module in model.modules():
            if isinstance(module, DeepseekMoE):
                module._ep_dispatcher = dispatcher
    # Engaged = layers carrying a non-None dispatcher (0 after detach).
    return sum(
        1
        for module in model.modules()
        if isinstance(module, DeepseekMoE)
        and getattr(module, "_ep_dispatcher", None) is not None
    )


def _ep_engagement_counts():
    """Optional tnd_ep telemetry (plan: the shared-core telemetry pattern
    gains tnd_ep counters). None when the op does not exist."""
    import torch

    try:
        op = torch.ops.tnd_ep.engagement_counts
    except Exception:  # noqa: BLE001 — namespace/op absent
        return None
    try:
        return [int(x) for x in op().flatten().tolist()]
    except Exception:  # noqa: BLE001
        return None


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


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
def _prestack_moe_experts(model) -> int:
    """Stack + free every DeepseekMoE's per-expert Linears while on CPU — the
    GLM rig's 40 GB-card memory discipline (avoids the ~2× transient when the
    lazy first-forward stack runs on GPU)."""
    from tnd.models.deepseek import DeepseekMoE

    n = 0
    for module in model.modules():
        if isinstance(module, DeepseekMoE):
            module.process_weights_after_loading(free_experts=True)
            n += 1
    return n


def _load_model_for_ep(model_path: str, rank: int, world_size: int,
                       device: str, tp_world: int | None = None):
    """world=1: plain load + CPU pre-stack + GPU move (GLM-rig discipline).
    world>1: the T4 env-deduced sharded load (``TND_EP_WORLD_SIZE`` /
    ``TND_EP_RANK`` → ``tnd.config.ep_expert_shard``; fails loud when absent).
    The env is set HERE (before the load walks run) and restored after.

    When ``tp_world`` is provided, ``TND_TP_WORLD_SIZE``/``TND_TP_RANK`` are
    also injected before the load so the loader shards attention/dense-FFN
    weights for the TP+EP hybrid composition. The caller is responsible for
    attaching the real ``TpGroup`` after load."""
    from tnd.model_loader import load_model

    env_keys = ("TND_EP_WORLD_SIZE", "TND_EP_RANK",
                "TND_TP_WORLD_SIZE", "TND_TP_RANK")
    prev = {k: os.environ.get(k) for k in env_keys}

    def _restore():
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    if world_size > 1:
        ok, why = _loader_ep_seam()
        if not ok:
            raise RuntimeError(why)
        os.environ["TND_EP_WORLD_SIZE"] = str(world_size)
        os.environ["TND_EP_RANK"] = str(rank)
        if tp_world is not None:
            os.environ["TND_TP_WORLD_SIZE"] = str(tp_world)
            os.environ["TND_TP_RANK"] = str(rank)
    try:
        # CPU load + pre-stack + GPU move (same 40 GB-card discipline as
        # world=1): the sharded load brings in only this rank's local
        # experts, and pre-stacking on CPU avoids the ~2× transient when
        # the lazy first-forward stack would run on-GPU.
        model, cfg = load_model(model_path, dtype="bfloat16", device="cpu")
    finally:
        _restore()
    _prestack_moe_experts(model)
    model = model.to(device)
    return model, cfg


def _build_cache_and_runner(cfg, max_rows: int, blocks_per_seq: int,
                            device: str):
    """One MLAPagedKVCache + FlashInferMLADecodeRunner sized for the larger of
    the decode batch and the biggest graph bucket, with spare blocks left
    unassigned (the KV-invariant snapshot region)."""
    import torch
    from tnd.flashinfer_attention import FlashInferMLADecodeRunner
    from tnd.kv_cache import MLAPagedKVCache

    num_blocks = max_rows * blocks_per_seq + 8
    cache = MLAPagedKVCache(
        num_layers=cfg.num_hidden_layers, num_blocks=num_blocks,
        block_size=_PAGE, kv_lora_rank=cfg.kv_lora_rank,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        dtype=torch.bfloat16, device=device,
    )
    runner = FlashInferMLADecodeRunner(
        max_num_seqs=max_rows, max_blocks_per_seq=blocks_per_seq,
        page_size=_PAGE, num_heads=cfg.num_attention_heads,
        kv_lora_rank=cfg.kv_lora_rank, qk_rope_head_dim=cfg.qk_rope_head_dim,
        dtype=torch.bfloat16, device=device,
    )
    cache._mla_runner = runner
    return cache, runner


# ----------------------------------------------------------------------
# Greedy decode driver (mirrors tests/test_mla_graph_decode.py's model-level
# prefill/decode wiring; EOS deliberately ignored — the rig compares logits
# at fixed positions, not text).
# ----------------------------------------------------------------------
def tokenize_padded(tokenizer, prompts: list) -> list:
    """Tokenize and RIGHT-pad every prompt to the max length with a fixed pad
    id. The LOCKSTEP-M invariant (ep_dispatcher.h): every rank must call
    ep_dispatch with the same M = T·top_k per step — DP halves of unpadded
    prompts would give different prefill row counts per rank and trap the
    plan finalize kernel. Padding to a common length makes prefill rows equal
    on every rank (decode rows are equal by construction). Pad tokens sit
    AFTER the real prompt; they are identical in every run (baseline, both
    ranks, pre-EP reference), so the comparison stays apples-to-apples."""
    enc = [tokenizer(p, return_tensors="pt").input_ids[0].tolist()
           for p in prompts]
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    max_len = max(len(e) for e in enc)
    return [e + [int(pad_id)] * (max_len - len(e)) for e in enc]


def greedy_decode(model, cfg, cache, id_lists: list, n_tokens: int,
                  device: str) -> dict:
    """Greedy-decode pre-tokenized `id_lists` as one ragged batch; returns
    ``{local_idx: {"tokens": [t0..], "logits": fp32 CPU [n_tokens, V]}}``
    where position 0 is the prefill last-row logits and positions 1..T-1 are
    the decode-step logits."""
    import itertools

    import numpy as np
    import torch

    B = len(id_lists)
    plens = [len(e) for e in id_lists]
    bps = (max(plens) + n_tokens + _PAGE - 1) // _PAGE
    runner = cache._mla_runner

    tok = torch.tensor([t for e in id_lists for t in e],
                       dtype=torch.long, device=device)
    pos = torch.tensor(
        [j for pl in plens for j in range(pl)], dtype=torch.long, device=device)
    slot = torch.tensor(
        [i * bps * _PAGE + j for i, pl in enumerate(plens) for j in range(pl)],
        dtype=torch.int32, device=device)
    bt = torch.tensor(
        [[i * bps + b for b in range(bps)] for i in range(B)],
        dtype=torch.int32, device=device)
    sl = torch.tensor(plens, dtype=torch.int32, device=device)
    qsl = torch.tensor([0] + list(itertools.accumulate(plens)),
                       dtype=torch.int32, device=device)

    with torch.inference_mode():
        logits = model(
            token_ids=tok, positions=pos, kv_cache=cache, slot_mapping=slot,
            block_table=bt, seq_lens=sl, query_start_loc=qsl,
            num_decodes=0, num_prefills=B, max_seq_len=max(plens),
        )
    vocab = logits.shape[-1]
    out = {
        i: {"tokens": [], "logits": torch.empty(n_tokens, vocab,
                                                dtype=torch.float32)}
        for i in range(B)
    }
    cur = []
    for i in range(B):
        row = logits[qsl[i + 1] - 1].float().cpu()
        out[i]["logits"][0] = row
        nxt = int(row.argmax(-1))
        out[i]["tokens"].append(nxt)
        cur.append(nxt)

    for g in range(1, n_tokens):
        token_ids = np.array(cur, dtype=np.int32)
        positions = np.array([pl + g - 1 for pl in plens], dtype=np.int32)
        slots = np.array(
            [i * bps * _PAGE + plens[i] + g - 1 for i in range(B)],
            dtype=np.int32)
        seq_lens = np.array([pl + g for pl in plens], dtype=np.int32)
        seq_lens_t = torch.from_numpy(seq_lens).to(device).int()
        runner.prepare(bt, seq_lens_t, scale=model.sm_scale)
        with torch.inference_mode():
            step_logits = model(
                token_ids=torch.from_numpy(token_ids).long().to(device),
                positions=torch.from_numpy(positions).long().to(device),
                kv_cache=cache,
                slot_mapping=torch.from_numpy(slots).to(device),
                block_table=bt,
                seq_lens=seq_lens_t,
                query_start_loc=torch.from_numpy(
                    np.arange(B + 1, dtype=np.int32)).to(device),
                num_decodes=B, num_prefills=0,
                max_seq_len=int(seq_lens.max()),
            )
        runner._plan_valid = False  # model_runner post-forward contract
        for i in range(B):
            row = step_logits[i].float().cpu()
            out[i]["logits"][g] = row
            nxt = int(row.argmax(-1))
            out[i]["tokens"].append(nxt)
            cur[i] = nxt
    return out


# ----------------------------------------------------------------------
# KV invariants (per rank): assigned blocks only, written rows finite.
# ----------------------------------------------------------------------
def _kv_check(cache, n_assigned_blocks: int, written_slots: list,
              snapshot) -> dict:
    import torch

    dev = cache.cache.device
    unused_after = cache.cache[:, n_assigned_blocks:, :, :]
    untouched = bool(torch.equal(unused_after, snapshot))
    idx_b = torch.tensor([s // _PAGE for s in written_slots], device=dev)
    idx_o = torch.tensor([s % _PAGE for s in written_slots], device=dev)
    rows = cache.cache[:, idx_b, idx_o, :]
    finite = bool(torch.isfinite(rows.float()).all())
    return {
        "unused_blocks_bitwise_untouched": untouched,
        "written_latents_finite": finite,
        "n_written_slots": len(written_slots),
        "ok": untouched and finite,
    }


def _kv_snapshot(cache, n_assigned_blocks: int):
    return cache.cache[:, n_assigned_blocks:, :, :].clone()


# ----------------------------------------------------------------------
# Graph capture probes (T6) + zero-Python profile (T7) + a2a latency (T7).
# ----------------------------------------------------------------------
def _probe_prefill(model, cache, id_lists: list, bps: int, device: str) -> None:
    import itertools

    import torch

    tok, pos, slot, bt_rows = [], [], [], []
    for i, p in enumerate(id_lists):
        tok += list(p)
        pos += list(range(len(p)))
        slot += [i * bps * _PAGE + j for j in range(len(p))]
        bt_rows.append([i * bps + b for b in range(bps)])
    qsl = [0] + list(itertools.accumulate(len(p) for p in id_lists))
    with torch.inference_mode():
        model(
            token_ids=torch.tensor(tok, dtype=torch.long, device=device),
            positions=torch.tensor(pos, dtype=torch.long, device=device),
            kv_cache=cache,
            slot_mapping=torch.tensor(slot, dtype=torch.int32, device=device),
            block_table=torch.tensor(bt_rows, dtype=torch.int32, device=device),
            seq_lens=torch.tensor([len(p) for p in id_lists],
                                  dtype=torch.int32, device=device),
            query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=device),
            num_decodes=0, num_prefills=len(id_lists),
            max_seq_len=max(len(p) for p in id_lists),
        )


def _probe_decode_arrays(id_lists: list, new_tokens: list, bps: int,
                         vocab: int) -> dict:
    import numpy as np

    bs = len(id_lists)
    plen = [len(p) for p in id_lists]
    return {
        "token_ids": np.array(new_tokens, dtype=np.int32),
        "positions": np.array(plen, dtype=np.int32),
        "slot_mapping": np.array(
            [i * bps * _PAGE + plen[i] for i in range(bs)], dtype=np.int32),
        "block_table": np.array(
            [[i * bps + b for b in range(bps)] for i in range(bs)],
            dtype=np.int32),
        "seq_lens": np.array([p + 1 for p in plen], dtype=np.int32),
        "query_start_loc": np.arange(bs + 1, dtype=np.int32),
        "sample_indices": np.arange(bs, dtype=np.int32),
        "logit_bitmasks": np.full((bs, (vocab + 31) // 32), -1, dtype=np.int32),
    }


def _eager_probe_tokens(model, cache, arrays: dict, device: str):
    import torch

    runner = cache._mla_runner
    bt = torch.from_numpy(arrays["block_table"]).to(device).int()
    sl = torch.from_numpy(arrays["seq_lens"]).to(device).int()
    # prepare inside inference_mode too: after capture_all the runner's plan
    # buffers may be inference tensors (same idiom as _replays below).
    with torch.inference_mode():
        runner.prepare(bt, sl, scale=model.sm_scale)
        logits = model(
            token_ids=torch.from_numpy(arrays["token_ids"]).long().to(device),
            positions=torch.from_numpy(arrays["positions"]).long().to(device),
            kv_cache=cache,
            slot_mapping=torch.from_numpy(arrays["slot_mapping"]).to(device),
            block_table=bt, seq_lens=sl,
            query_start_loc=torch.from_numpy(
                arrays["query_start_loc"]).to(device),
            num_decodes=len(arrays["token_ids"]), num_prefills=0,
            max_seq_len=int(arrays["seq_lens"].max()),
        )
    runner._plan_valid = False
    sidx = torch.from_numpy(arrays["sample_indices"]).long().to(device)
    return logits[sidx].argmax(-1).cpu()


def graph_capture_probes(model, cfg, cache, buckets: tuple, bps: int,
                         device: str, barrier=None) -> dict:
    """capture_all() green at every bucket, then per bucket replay ==
    eager token-exact (the gate's argmax leg, strictly strengthened).

    Probe sequences are FIXED 5-token synthetic id lists — identical length
    and count on every rank, which the LOCKSTEP-M invariant requires
    (ep_dispatcher.h: equal M per step across ranks or the plan finalize
    kernel traps)."""
    import torch
    from tnd.cuda_graph import CUDAGraphRunner

    runner = CUDAGraphRunner(
        model=model, kv_cache=cache, max_batch_size=max(buckets),
        max_blocks_per_seq=bps, vocab_size=cfg.vocab_size, device=device,
        buckets=tuple(buckets), mla_template=cache._mla_runner,
        eos_token_ids=getattr(cfg, "eos_token_id", None),
    )
    report = {"buckets": list(buckets), "captured": [], "probes": {},
              "green": False}
    if barrier:
        barrier("pre-capture")
    with torch.inference_mode():
        runner.capture_all()
    if barrier:
        barrier("post-capture")
    report["captured"] = sorted(int(b) for b in runner._graphs_mla.keys())

    ok = True
    for bucket in buckets:
        id_lists = [[3 + 13 * i + j for j in range(5)] for i in range(bucket)]
        new_tokens = [11 + i for i in range(bucket)]
        if barrier:
            barrier(f"pre-probe-{bucket}")
        _probe_prefill(model, cache, id_lists, bps, device)
        arrays = _probe_decode_arrays(id_lists, new_tokens, bps,
                                      cfg.vocab_size)
        eager = _eager_probe_tokens(model, cache, arrays, device)
        with torch.inference_mode():
            graph_tok, _finished = runner.run(
                token_ids_cpu=arrays["token_ids"],
                positions_cpu=arrays["positions"],
                slot_mapping_cpu=arrays["slot_mapping"],
                block_table_cpu=arrays["block_table"],
                seq_lens_cpu=arrays["seq_lens"],
                query_start_loc_cpu=arrays["query_start_loc"],
                sample_indices_cpu=arrays["sample_indices"],
                logit_bitmasks_cpu=arrays["logit_bitmasks"],
                mla_active=True,
            )
        if barrier:
            barrier(f"post-probe-{bucket}")
        match = bool(torch.equal(eager.int(), graph_tok.cpu().int()))
        report["probes"][str(bucket)] = {
            "rows": bucket, "replay_equals_eager_tokens": match,
        }
        ok = ok and match
    report["green"] = ok and report["captured"] == sorted(buckets)

    # Zero-Python evidence on the REPLAYED decode step (plan gate evidence
    # (a): profiler on a graphed decode step shows no aten::item / D2H sync).
    if barrier:
        barrier("pre-profile-replays")
    id_lists = [[3, 5, 7, 9, 11]]
    _probe_prefill(model, cache, id_lists, bps, device)
    arrays = _probe_decode_arrays(id_lists, [11], bps, cfg.vocab_size)

    def _replays():
        # inference_mode mirrors the production model_runner.forward (and the
        # per-bucket replays above): capture_all runs under inference_mode, so
        # the MLA runner's plan buffers may be inference tensors — updating
        # them outside inference_mode raises (test_mla_graph_decode.py:204).
        with torch.inference_mode():
            for _ in range(3):
                runner.run(
                    token_ids_cpu=arrays["token_ids"],
                    positions_cpu=arrays["positions"],
                    slot_mapping_cpu=arrays["slot_mapping"],
                    block_table_cpu=arrays["block_table"],
                    seq_lens_cpu=arrays["seq_lens"],
                    query_start_loc_cpu=arrays["query_start_loc"],
                    sample_indices_cpu=arrays["sample_indices"],
                    logit_bitmasks_cpu=arrays["logit_bitmasks"],
                    mla_active=True,
                )

    def _bare_replays():
        # The plan's gate evidence (a) scopes zero-D2H to the CAPTURED region
        # and the EP ops. Profile the bare graph replay: the full runner.run
        # wrapper above also calls prepare() -> FlashInfer wrapper.plan(),
        # whose host-sync is the pre-existing v48 runner contract (plan runs
        # outside the captured region BY DESIGN — flashinfer_attention.py's
        # "plan() runs OUTSIDE the captured region (it host-syncs)"), not an
        # EP-path artifact. Reported below as informational.
        with torch.inference_mode():
            graph = runner._graphs_mla[min(buckets)]
            for _ in range(3):
                graph.replay()

    zp_run = zero_python_profile(_replays)
    zp_replay = zero_python_profile(_bare_replays)
    report["zero_python"] = {
        "aten_item_events": zp_replay["aten_item_events"],
        "dtoh_memcpy_events": zp_replay["dtoh_memcpy_events"],
        "ok": zp_replay["ok"],
        "runner_run_wrapper_informational": zp_run,
    }
    if barrier:
        barrier("post-profile-replays")
    return report


def zero_python_profile(fn) -> dict:
    """torch.profiler around `fn` (replayed decode steps): the EP ops must
    contain no ``aten::item``/DtoH sync (plan: zero Python in the step path,
    no D2H in dispatch/combine/plan). HtoD populate copies are the existing
    runner contract and are NOT counted."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
    n_item = 0
    n_dtoh = 0
    for evt in prof.key_averages():
        name = evt.key
        if "aten::item" in name or "_local_scalar_dense" in name:
            n_item += evt.count
        if "DtoH" in name:
            n_dtoh += evt.count
    return {"aten_item_events": n_item, "dtoh_memcpy_events": n_dtoh,
            "ok": n_item == 0 and n_dtoh == 0}


def bench_a2a(dispatcher, n_experts: int, top_k: int, hidden: int,
              buckets: tuple, device: str, iters: int = 20) -> dict:
    """Capacity-fixed dispatch/combine latency per bucket (T7's curve for
    Phase 1). All ranks run the identical loop so the collectives match;
    CUDA events measure stream time including peer wait."""
    import torch

    dev = torch.device(device)
    out = {}
    for b in buckets:
        h = torch.randn(b, hidden, device=dev, dtype=torch.bfloat16)
        ids = torch.randint(0, n_experts, (b, top_k), device=dev,
                            dtype=torch.int32)
        w = torch.rand(b, top_k, device=dev, dtype=torch.float32)
        for _ in range(3):  # warmup
            rx, _rw, _rid = _ep_dispatch(dispatcher, h, ids, w)
            _ep_combine(dispatcher, rx)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            rx, _rw, _rid = _ep_dispatch(dispatcher, h, ids, w)
            _ep_combine(dispatcher, rx)
        end.record()
        torch.cuda.synchronize()
        out[str(b)] = round(start.elapsed_time(end) / iters, 4)
    return {"iters": iters, "ms_per_dispatch_combine": out}


def peer_byte_probe(dispatcher, world_size: int, rank: int, n_experts: int,
                    top_k: int, hidden: int, device: str) -> dict:
    """Law 4 evidence at the rig level: a synthetic dispatch with
    rank-distinct bf16-exact patterns must place PEER rows in this rank's
    receive packet (world>1), proving real bytes crossed on the same
    dispatcher the parity run used. The packet is wire-shaped [N*M, K] with
    M = T·top_k; the peer's rows land in the peer's segment, so the scan
    covers the whole slab."""
    import torch

    dev = torch.device(device)
    k, t = top_k, 2
    e_loc = n_experts // world_size
    col = (torch.arange(hidden, dtype=torch.float32) % 16.0) / 16.0
    patterns = [(r * 2.0 + col).to(torch.bfloat16).to(dev)
                for r in range(world_size)]
    h = patterns[rank].unsqueeze(0).repeat(t, 1).contiguous()
    # ids [t, k]: alternating local-shard / peer-shard experts (rank-
    # independent: expert tok lives on rank 0, e_loc+tok on rank 1), so each
    # rank keeps k//2 slots per token and sends k//2 to the peer. Every row
    # of h is the rank's full pattern, so each of the peer's t*(k//2) slots
    # destined to this shard lands here carrying the peer's pattern row.
    ids = torch.tensor(
        [[tok, e_loc + tok] * (k // 2) for tok in range(t)],
        dtype=torch.int32, device=dev)
    w = torch.zeros(t, k, dtype=torch.float32, device=dev)
    w[:, 0] = 1.0
    recv_x, _recv_w, _recv_ids = _ep_dispatch(dispatcher, h, ids, w)
    peer_rows = 0
    if world_size > 1:
        peer_rows = int(
            (recv_x == patterns[(rank + 1) % world_size].unsqueeze(0))
            .all(dim=-1).sum().item())
    expected = t * (k // 2) if world_size > 1 else 0
    ok = peer_rows == expected if world_size > 1 else True
    return {"peer_rows": peer_rows, "expected_peer_rows": expected, "ok": ok}


# ----------------------------------------------------------------------
# Gate (GLM-5.2 review semantics).
# ----------------------------------------------------------------------
def _compare_run_pairs(ref: dict, got: dict) -> dict:
    """Compare two decode runs ({idx: {tokens, logits}}). Gate: cos >= 0.999
    POOLED over positions 1..T-1 across all prompts AND argmax agreement at
    ALL positions; pos-0 cos informational."""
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
        if t > 1:
            cos = F.cosine_similarity(
                r[1:].reshape(1, -1), g[1:].reshape(1, -1), dim=-1).item()
        else:
            cos = cos0
        r_a, g_a = r.argmax(-1), g.argmax(-1)
        p_agree = int((r_a == g_a).sum().item())
        agree += p_agree
        total += t
        if t > 1:
            ref_tail.append(r[1:].reshape(-1))
            got_tail.append(g[1:].reshape(-1))
        ref_pos0.append(r[0])
        got_pos0.append(g[0])
        per_prompt.append({
            "prompt_idx": int(idx),
            "tokens_ref": ref[idx]["tokens"],
            "tokens_got": got[idx]["tokens"],
            "cos": round(cos, 6),
            "pos0_cos_informational": round(cos0, 6),
            "max_abs": round(float((r - g).abs().max().item()), 6),
            "argmax_agree": f"{p_agree}/{t}",
            "pass": bool(cos >= COS_THRESHOLD and p_agree == t),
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
    verdict = ("PASS" if (pooled_cos >= COS_THRESHOLD and agree == total)
               else "FAIL")
    return {
        "cos": round(pooled_cos, 6),
        "pos0_cos_informational": round(pos0_cos, 6),
        "argmax_agree": f"{agree}/{total}",
        "per_prompt": per_prompt,
        "threshold": COS_THRESHOLD,
        "threshold_positions": threshold_positions,
        "verdict": verdict,
    }


# ----------------------------------------------------------------------
# World=2 worker (spawned child; top-level for pickling).
# ----------------------------------------------------------------------
def _rank_worker(rank: int, world_size: int, model_path: str,
                 id_lists_all: list, rank_indices: list, n_tokens: int,
                 out_dir: str, run_id: str, buckets: tuple,
                 eager_only: bool, tp_world: int | None = None) -> None:
    import torch

    torch.cuda.set_device(rank)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    device = "cuda"

    def barrier(tag: str) -> None:
        _file_barrier(out_dir, f"{run_id}-{tag}", rank, world_size)

    model, cfg = _load_model_for_ep(
        model_path, rank, world_size, device, tp_world=tp_world)
    n_experts = cfg.n_routed_experts

    # TP Phase 0: attach the real TpGroup when the hybrid composition is
    # requested. The loader already attention-sharded from the same env; this
    # binds the NCCL collectives so the forward all-reduce/all-gather fire.
    if tp_world is not None and tp_world > 1:
        from tnd._tp_ops import make_tp_group
        tp_group = make_tp_group(tp_world, rank, cfg.hidden_size)
        model.attach_tp_group(tp_group)
    top_k = cfg.num_experts_per_tok
    hidden = cfg.hidden_size
    assert n_experts % world_size == 0, (
        f"E={n_experts} % N={world_size} != 0 must abort at init (rule 3)")

    dispatcher = _make_dispatcher(
        world_size, rank, n_experts, top_k, hidden, MAX_TOKENS_CAPACITY)
    n_attached = attach_ep_dispatcher(model, dispatcher)
    n_moe = sum(1 for m in model.modules()
                if type(m).__name__ == "DeepseekMoE")
    assert n_attached == n_moe and n_moe > 0, (
        f"dispatcher attached to {n_attached}/{n_moe} MoE layers")

    my_indices = list(rank_indices[rank])
    my_ids = [id_lists_all[i] for i in my_indices]
    bps = (max(len(e) for e in id_lists_all)
           + n_tokens + _PAGE - 1) // _PAGE
    max_rows = max(len(my_ids), max(buckets))
    cache, _runner = _build_cache_and_runner(cfg, max_rows, bps, device)

    snapshot = _kv_snapshot(cache, max_rows * bps)
    results = greedy_decode(model, cfg, cache, my_ids, n_tokens, device)
    plens = [len(e) for e in my_ids]
    written = [
        i * bps * _PAGE + s
        for i, pl in enumerate(plens) for s in range(pl + n_tokens - 1)
    ]
    kv_report = _kv_check(cache, max_rows * bps, written, snapshot)
    assert kv_report["ok"], f"rank {rank}: KV invariant failed: {kv_report}"

    engagement = {
        "attached_layers": n_attached,
        "moe_layers": n_moe,
        "telemetry_counts": _ep_engagement_counts(),
        "peer_byte_probe": peer_byte_probe(
            dispatcher, world_size, rank, n_experts, top_k, hidden, device),
    }
    assert engagement["peer_byte_probe"]["ok"], (
        f"rank {rank}: no peer bytes crossed (Law 4)")

    graph_report = {"green": None, "skipped": "eager_only"}
    profile_report = {"ok": None, "skipped": "eager_only"}
    a2a_report = {}
    if not eager_only:
        graph_report = graph_capture_probes(
            model, cfg, cache, buckets, bps, device, barrier=barrier)
        barrier("pre-profile")

        def _ep_steps():
            # Profile evidence (plan: "no aten::item/D2H sync inside the EP
            # ops"): drive the dispatch/combine pair directly at decode
            # shapes. All ranks run the identical sequence, so the
            # collectives stay matched without further barriers.
            rows = max(1, len(my_ids))
            for _ in range(5):
                ids = torch.randint(0, n_experts, (rows, top_k),
                                    device=device, dtype=torch.int32)
                h = torch.randn(rows, hidden, device=device,
                                dtype=torch.bfloat16)
                w = torch.rand(rows, top_k, device=device,
                               dtype=torch.float32)
                rx, _rw, _rid = _ep_dispatch(dispatcher, h, ids, w)
                _ep_combine(dispatcher, rx)
            torch.cuda.synchronize()

        profile_report = zero_python_profile(_ep_steps)
        barrier("pre-bench")
        a2a_report = bench_a2a(dispatcher, n_experts, top_k, hidden, buckets,
                               device)

    torch.save(
        {my_indices[i]: results[i] for i in range(len(my_indices))},
        os.path.join(out_dir, f"rank{rank}.pt"),
    )
    report = {
        "rank": rank,
        "kv_invariants": kv_report,
        "engagement": engagement,
        "graph_capture": graph_report,
        "zero_python": profile_report,
        "a2a_latency_ms": a2a_report,
    }
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(report, f)


# ----------------------------------------------------------------------
# Orchestration.
# ----------------------------------------------------------------------
def run_parity(model_path: str, out_dir: str, n_tokens: int = 16,
               world_size: int = 2, eager_only: bool = False,
               buckets: tuple = GRAPH_BUCKETS, device: str = "cuda",
               tp_world_size: int | None = None) -> dict:
    """Phase-0 gate: EP=world vs EP=1 (same code path) + EP=1 vs pre-EP fused
    (third reference). Returns the summary dict the CLI prints as one JSON
    line and the tests assert on.

    ``tp_world_size`` (optional) enables the TP+EP hybrid composition for
    Phase 2: the Phase-A EP=1 reference remains TP=1, while Phase-B spawns
    attach a real ``TpGroup`` in addition to the ``EpDispatcher``."""
    import gc
    import uuid

    import torch
    from transformers import AutoTokenizer

    os.makedirs(out_dir, exist_ok=True)
    prompts = list(DEFAULT_PROMPTS)
    assert len(prompts) % world_size == 0, "prompt set must split evenly"
    half = len(prompts) // world_size
    rank_indices = [list(range(r * half, (r + 1) * half))
                    for r in range(world_size)]

    print(f"phase A: world=1 baseline through the SAME EP code path "
          f"(device={device}) ...", file=sys.stderr)
    # Phase A is strictly world=1 — pin the loader's EP env so a leaked
    # TND_EP_WORLD_SIZE from the calling shell can never shard the baseline.
    os.environ["TND_EP_WORLD_SIZE"] = "1"
    os.environ["TND_EP_RANK"] = "0"
    model, cfg = _load_model_for_ep(model_path, 0, 1, device)
    n_experts = cfg.n_routed_experts
    top_k = cfg.num_experts_per_tok
    hidden = cfg.hidden_size
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    id_lists = tokenize_padded(tokenizer, prompts)  # LOCKSTEP-M equal lengths
    bps = (max(len(e) for e in id_lists) + n_tokens + _PAGE - 1) // _PAGE
    max_rows = max(len(prompts), max(buckets))

    dispatcher1 = _make_dispatcher(
        1, 0, n_experts, top_k, hidden, MAX_TOKENS_CAPACITY)
    n_attached = attach_ep_dispatcher(model, dispatcher1)
    assert n_attached > 0, "no DeepseekMoE layers found to attach to"

    cache, _runner = _build_cache_and_runner(cfg, max_rows, bps, device)
    snapshot = _kv_snapshot(cache, max_rows * bps)
    ep1 = greedy_decode(model, cfg, cache, id_lists, n_tokens, device)
    plens = [len(e) for e in id_lists]
    written = [
        i * bps * _PAGE + s
        for i, pl in enumerate(plens) for s in range(pl + n_tokens - 1)
    ]
    kv_ep1 = _kv_check(cache, max_rows * bps, written, snapshot)
    assert kv_ep1["ok"], f"world=1 EP-path KV invariant failed: {kv_ep1}"

    graph_ep1 = {"green": None, "skipped": "eager_only"}
    profile_ep1 = {"ok": None, "skipped": "eager_only"}
    a2a_ep1 = {}
    if not eager_only:
        print("phase A: world=1 graph capture probes ...", file=sys.stderr)
        graph_ep1 = graph_capture_probes(
            model, cfg, cache, buckets, bps, device)

        def _ep_steps():
            for _ in range(5):
                ids = torch.randint(0, n_experts, (4, top_k), device=device,
                                    dtype=torch.int32)
                h = torch.randn(4, hidden, device=device, dtype=torch.bfloat16)
                w = torch.rand(4, top_k, device=device, dtype=torch.float32)
                rx, _rw, _rid = _ep_dispatch(dispatcher1, h, ids, w)
                _ep_combine(dispatcher1, rx)
            torch.cuda.synchronize()

        profile_ep1 = zero_python_profile(_ep_steps)
        a2a_ep1 = bench_a2a(dispatcher1, n_experts, top_k, hidden, buckets,
                            device)

    print("phase A: pre-EP fused reference (dispatcher detached) ...",
          file=sys.stderr)
    attach_ep_dispatcher(model, None)
    cache2, _runner2 = _build_cache_and_runner(cfg, max_rows, bps, device)
    preep = greedy_decode(model, cfg, cache2, id_lists, n_tokens, device)

    del cache, cache2, model
    # Drop the EP=1 dispatcher (and its NCCL communicator) before the spawn —
    # rebound to None rather than `del` so the _ep_steps closure above stays
    # in scope for linters; the reference count is what matters to the GC.
    dispatcher1 = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gate_ep1_vs_preep = _compare_run_pairs(
        {i: ep1[i] for i in range(len(prompts))},
        {i: preep[i] for i in range(len(prompts))})

    gate_ep2_vs_ep1 = None
    rank_reports = {}
    if world_size > 1:
        print(f"phase B: world={world_size} spawn ({half} prompt(s)/rank) ...",
              file=sys.stderr)
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = str(_free_port())
        os.environ["TND_EP_BOOTSTRAP_PORT"] = str(_free_port())
        # Inject TP world size for Phase-B workers; rank is set per child.
        prev_tp_world = os.environ.get("TND_TP_WORLD_SIZE")
        if tp_world_size is not None:
            os.environ["TND_TP_WORLD_SIZE"] = str(tp_world_size)
        run_id = uuid.uuid4().hex[:12]
        try:
            torch.multiprocessing.spawn(
                _rank_worker,
                args=(world_size, model_path, id_lists, rank_indices, n_tokens,
                      out_dir, run_id, tuple(buckets), eager_only,
                      tp_world_size),
                nprocs=world_size,
                join=True,
            )
        finally:
            if tp_world_size is None:
                os.environ.pop("TND_TP_WORLD_SIZE", None)
            else:
                if prev_tp_world is None:
                    os.environ.pop("TND_TP_WORLD_SIZE", None)
                else:
                    os.environ["TND_TP_WORLD_SIZE"] = prev_tp_world
        got = {}
        for r in range(world_size):
            blob = torch.load(os.path.join(out_dir, f"rank{r}.pt"),
                              map_location="cpu", weights_only=False)
            got.update(blob)
            with open(os.path.join(out_dir, f"rank{r}.json")) as f:
                rank_reports[str(r)] = json.load(f)
        ref = {i: ep1[i] for i in range(len(prompts))}
        gate_ep2_vs_ep1 = _compare_run_pairs(ref, got)

    components = {
        "ep1_vs_preep": gate_ep1_vs_preep["verdict"] == "PASS",
        "kv_ep1": kv_ep1["ok"],
    }
    if gate_ep2_vs_ep1 is not None:
        components["ep2_vs_ep1"] = gate_ep2_vs_ep1["verdict"] == "PASS"
        components["kv_ranks"] = all(
            rep["kv_invariants"]["ok"] for rep in rank_reports.values())
        components["engagement"] = all(
            rep["engagement"]["peer_byte_probe"]["ok"]
            for rep in rank_reports.values())
    if not eager_only:
        components["graph_ep1"] = bool(graph_ep1.get("green"))
        components["zero_python_ep1"] = (
            bool(profile_ep1.get("ok"))
            and bool(graph_ep1.get("zero_python", {}).get("ok"))
        )
        if rank_reports:
            components["graph_ranks"] = all(
                rep["graph_capture"].get("green")
                for rep in rank_reports.values())
            components["zero_python_ranks"] = all(
                rep["zero_python"].get("ok")
                and rep["graph_capture"].get("zero_python", {}).get("ok")
                for rep in rank_reports.values())
    verdict = "PASS" if all(components.values()) else "FAIL"

    return {
        "rig": "ep_phase0_parity_deepseek",
        "repo": HF_REPO,
        "weights": model_path,
        "world_size": world_size,
        "tp_world_size": tp_world_size,
        "tokens": n_tokens,
        "eager_only": eager_only,
        "prompts": prompts,
        "buckets": list(buckets),
        "ep2_vs_ep1": gate_ep2_vs_ep1,
        "ep1_vs_preep": gate_ep1_vs_preep,
        "kv_invariants_ep1": kv_ep1,
        "rank_reports": rank_reports,
        "graph_capture_ep1": graph_ep1,
        "zero_python_ep1": profile_ep1,
        "a2a_latency_ep1": a2a_ep1,
        "components": components,
        "threshold": COS_THRESHOLD,
        "threshold_positions": "1..T-1",
        "assumptions": _ASSUMPTIONS,
        "verdict": verdict,
    }


# ----------------------------------------------------------------------
# Pytest.
# ----------------------------------------------------------------------
class TestEpParityGateMath(unittest.TestCase):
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


@unittest.skipUnless(_OK, _SKIP)
@unittest.skipUnless(_WEIGHTS_PATH is not None, _WEIGHTS_DETAIL)
class TestEpParityWorld1(unittest.TestCase):
    """EP=1 degenerate self-check on one GPU: the SAME EP code path must
    match the pre-EP fused path within the gate (composition rules 1+2), with
    KV invariants, graph capture and the zero-Python profile."""

    def test_world1_ep_vs_preep(self):
        import tempfile

        with tempfile.TemporaryDirectory(prefix="ep-parity-w1-") as out_dir:
            summary = run_parity(
                _WEIGHTS_PATH, out_dir, n_tokens=8, world_size=1,
                eager_only=False, buckets=(1, 2, 4),
            )
        self.assertEqual(
            summary["verdict"], "PASS",
            f"components: {summary['components']}; "
            f"ep1_vs_preep cos {summary['ep1_vs_preep']['cos']:.6f} "
            f"argmax {summary['ep1_vs_preep']['argmax_agree']}",
        )


@unittest.skipUnless(_OK, _SKIP)
@unittest.skipUnless(_WEIGHTS_PATH is not None, _WEIGHTS_DETAIL)
@unittest.skipUnless(_SEAM_OK, _SEAM_SKIP)
class TestEpParityWorld2(unittest.TestCase):
    """The Phase-0 gate: EP=2 on 2 GPUs vs the EP=1 baseline (T5 eager + T6
    capture + T7 rig evidence)."""

    def test_world2_parity(self):
        import tempfile

        import torch

        if torch.cuda.device_count() < 2:
            self.skipTest("EP=2 rig needs 2 GPUs (a2-highgpu-2g)")
        with tempfile.TemporaryDirectory(prefix="ep-parity-w2-") as out_dir:
            summary = run_parity(
                _WEIGHTS_PATH, out_dir, n_tokens=8, world_size=2,
                eager_only=False, buckets=(1, 2, 4),
            )
        self.assertEqual(
            summary["verdict"], "PASS",
            f"components: {summary['components']}; "
            f"ep2_vs_ep1 cos {summary['ep2_vs_ep1']['cos']:.6f} "
            f"argmax {summary['ep2_vs_ep1']['argmax_agree']}",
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
    p.add_argument("--eager-only", action="store_true",
                   help="skip the graph-capture / zero-Python sections (T5 only)")
    p.add_argument("--world-size", type=int, default=2, choices=(1, 2),
                   help="EP world size (default 2; 1 = degenerate self-check)")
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

        out_dir = tempfile.mkdtemp(prefix="ep-parity-")
    print(f"weights={model_path} out={out_dir} world={args.world_size} "
          f"tokens={args.tokens} eager_only={args.eager_only}", file=sys.stderr)

    summary = run_parity(
        model_path, out_dir, n_tokens=args.tokens,
        world_size=args.world_size, eager_only=args.eager_only,
    )
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    def _line(gate):
        if gate is None:
            return "n/a"
        return (f"cos({gate['threshold_positions']})={gate['cos']:.6f} "
                f"argmax={gate['argmax_agree']} pos0={gate['pos0_cos_informational']:.6f} "
                f"-> {gate['verdict']}")

    print(f"ep2_vs_ep1: {_line(summary['ep2_vs_ep1'])}", file=sys.stderr)
    print(f"ep1_vs_preep: {_line(summary['ep1_vs_preep'])}", file=sys.stderr)
    print(f"components: {summary['components']}", file=sys.stderr)
    print(f"verdict: {summary['verdict']} (threshold {COS_THRESHOLD}, "
          f"positions 1..T-1)", file=sys.stderr)
    print(json.dumps(summary))
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
