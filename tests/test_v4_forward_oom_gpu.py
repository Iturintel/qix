#!/usr/bin/env python3
"""A toy DeepSeek-V4 prompt forward that runs out of GPU memory halfway through
its layers, driven by the real C++ engine
(the forward out-of-memory fix).

Five requests (prompts of 300-900 tokens, 256-token chunks, so long prompts run
in several chunks next to other requests' rows) run three times:

- ``ref``: undisturbed. The reference tokens.
- ``retry``: on the 4th forward that carries prompt rows, the server's test
  switch (``TND_TEST_FORWARD_OOM``) raises ``torch.OutOfMemoryError`` at its
  150th torch call, partway through the layers. The step is undone with every row
  retried (``EngineCore.undo_failed_rows``, requeue), as the serve loop does on a
  request's first out-of-memory. Every request's tokens equal ``ref``.
- ``fail``: the same failure, but the rows are aborted, as on a request's second
  out-of-memory. Requests outside that step give ``ref``'s tokens; the failed
  ones give nothing; each failed prompt submitted again afterwards gives
  ``ref``'s tokens (its earlier chunks are hit in the prefix cache and are
  valid; the failed chunk is recomputed).

The model is fp32 so a near-tie in the greedy argmax is not decided by rounding
noise. Needs a GPU and the compiled engine in ``build/``; under 1 GiB, about
10 s on an RTX 5080.
"""
from __future__ import annotations

import os
import sys
import types
from unittest import mock

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_BUILD = os.environ.get("TND_BUILD_DIR") or os.path.join(os.path.dirname(_HERE), "build")
sys.path.insert(0, _BUILD if os.path.isdir(os.path.join(_BUILD, "tnd")) else
                os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

BS = 128
PROMPTS = [900, 300, 700, 500, 820]
REPLY = 6
SLOTS = 4
CHUNK = 256
FAIL_AT = 4      # the 4th forward that carries prompt rows raises
AT_OP = 150      # at its 150th torch call (the toy's forward makes several hundred)


def _tokens(seed, n):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, 256, (n,), generator=g).tolist()


def _run(mode: str):
    from test_v4_host_tier_engine_gpu import CFG
    from tnd import EngineConfig, PagedAttentionEngine
    from tnd.model_runner import GenerationModelRunner
    from tnd.models.deepseek_v4_runner import V4ForCausalLM

    blocks = 96
    cfg = EngineConfig()
    cfg.cache.num_gpu_blocks = blocks
    cfg.cache.block_size = BS
    cfg.cache.enable_prefix_caching = True
    cfg.scheduler.max_num_seqs = SLOTS
    cfg.scheduler.max_num_batched_tokens = CHUNK
    cfg.max_blocks_per_seq = 16
    engine = PagedAttentionEngine(cfg)
    core = engine._core
    core.set_request_slots(True)
    # Overlap accounting, as the async serve loop runs it: a step's num_computed
    # advance and its full blocks' hashes are committed when it is scheduled,
    # before its forward runs. That is what a failed forward must take back.
    core.set_overlap_mode(True)
    torch.manual_seed(0)
    with mock.patch.dict(os.environ, {"TND_V4_WINDOW_PLANES": "0", "TND_V4_MTP": "0"}):
        m = V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=4096,
                          dtype=torch.float32).to("cuda")
    m._kernels_calibrated = True
    m.set_spec_slot_space(SLOTS)

    class Cache:
        num_blocks, block_size, dtype = blocks, BS, torch.float32

    runner = types.SimpleNamespace(model=m, _request_slots=GenerationModelRunner._request_slots)
    state = {"failed": 0}
    # The server's own test switch (tnd.serve.install_forward_oom_injector): the
    # FAIL_AT-th forward with prompt rows raises at its AT_OP-th torch call, in
    # the middle of the layers.
    from tnd.serve import install_forward_oom_injector
    inj = None if mode == "ref" else install_forward_oom_injector(
        None, env={"TND_TEST_FORWARD_OOM": str(FAIL_AT), "TND_TEST_FORWARD_OOM_AT_OP": str(AT_OP)})
    ops = {"n": 0}

    prompts = {i + 1: _tokens(10 + i, n) for i, n in enumerate(PROMPTS)}
    out_tokens = {rid: [] for rid in prompts}
    prompt_of = dict(prompts)
    for rid, p in prompts.items():
        engine.add_request(rid, p, max_new_tokens=REPLY)
    failed_rids: list[int] = []
    resubmitted = {}
    next_rid = [100]
    steps = 0
    with torch.inference_mode():
        while steps < 2000:
            b = core.step_begin()
            steps += 1
            n = int(b["num_reqs"])
            if n == 0:
                if core.num_waiting() == 0 and core.num_running() == 0:
                    if mode == "fail" and failed_rids and not resubmitted:
                        for rid in failed_rids:
                            nr = next_rid[0]
                            next_rid[0] += 1
                            resubmitted[nr] = rid
                            out_tokens[nr] = []
                            prompt_of[nr] = prompts[rid]
                            engine.add_request(nr, prompts[rid], max_new_tokens=REPLY)
                        continue
                    break
                continue
            t = int(b["num_tokens"])
            ids = np.asarray(b["req_ids"][:n]).astype(np.uint64).copy()
            seq = np.asarray(b["seq_lens"][:n])
            qsl = np.asarray(b["query_start_loc"][:n + 1])
            GenerationModelRunner._bind_request_slots(runner, b)
            dev = "cuda"
            if inj is not None:
                inj.before(b)
            try:
                o = m(torch.from_numpy(np.asarray(b["token_ids"][:t]).astype(np.int64)).to(dev),
                      torch.from_numpy(np.asarray(b["positions"][:t]).astype(np.int64)).to(dev),
                      kv_cache=Cache(),
                      slot_mapping=torch.from_numpy(
                          np.asarray(b["slot_mapping"][:t]).astype(np.int64)).to(dev),
                      block_table=torch.from_numpy(
                          np.asarray(b["block_table"][:n]).astype(np.int64)).to(dev),
                      query_start_loc=torch.from_numpy(qsl.astype(np.int64)).to(dev),
                      num_decodes=int(b["num_decodes"]), num_prefills=int(b["num_prefills"]),
                      max_seq_len=int(seq.max()))
            except torch.OutOfMemoryError:
                inj.after()
                state["failed"] += 1
                torch.cuda.synchronize()
                ntok = np.diff(qsl).astype(np.int32)
                requeue = np.full(n, 1 if mode == "retry" else 0, dtype=np.uint8)
                core.undo_failed_rows(ids, ntok, requeue)
                if mode == "fail":
                    failed_rids.extend(int(r) for r in ids)
                torch.cuda.empty_cache()
                continue
            if inj is not None:
                inj.after()
            si = torch.from_numpy(np.asarray(b["sample_indices"][:n]).astype(np.int64)).to(dev)
            tok = o[si].float().argmax(-1).cpu().numpy().astype(np.int32)
            for i, rid in enumerate(ids.tolist()):
                if int(seq[i]) >= len(prompt_of[int(rid)]):
                    out_tokens[int(rid)].append(int(tok[i]))
            core.step_end(ids, tok, np.zeros(n, dtype=bool))
    res = {"tokens": out_tokens, "failed_steps": state["failed"], "failed_rids": failed_rids,
           "resubmitted": resubmitted, "steps": steps}
    del m, engine
    torch.cuda.empty_cache()
    return res


@pytest.fixture(scope="module")
def ref():
    return _run("ref")


def test_a_retried_step_gives_every_request_the_reference_tokens(ref):
    got = _run("retry")
    assert got["failed_steps"] == 1, "the injected out-of-memory never fired"
    for rid in ref["tokens"]:
        assert len(ref["tokens"][rid]) == REPLY
        assert got["tokens"][rid] == ref["tokens"][rid], f"request {rid}"


def test_a_failed_step_fails_its_rows_only_and_a_resubmission_recomputes(ref):
    got = _run("fail")
    assert got["failed_steps"] == 1
    failed = set(got["failed_rids"])
    assert failed, "no row was failed"
    for rid in ref["tokens"]:
        if rid in failed:
            assert got["tokens"][rid] == [] or len(got["tokens"][rid]) < REPLY
        else:
            assert got["tokens"][rid] == ref["tokens"][rid], f"request {rid}"
    assert set(got["resubmitted"].values()) == failed
    for nr, rid in got["resubmitted"].items():
        assert got["tokens"][nr] == ref["tokens"][rid], f"resubmitted request {rid}"
