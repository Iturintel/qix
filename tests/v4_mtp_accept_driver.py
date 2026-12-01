"""Drive DeepSeek-V4 MTP steps end to end on the CPU and print a trace.

Used by tests/test_v4_mtp_gpu_accept.py, which runs this script twice: once on
the working tree's ``python/tnd`` and once on a reference tree (HEAD before
plan-2026-11-09 M1a, extracted with ``git archive``), then compares the traces.
``TND_ACCEPT_PY`` names the ``python`` directory to import ``tnd`` from.

One run:
- builds the tiny V4 model with its MTP block (tests/test_v4_decode_indexer
  CFG, seed 0) inside a CPU shell of the REAL `GenerationModelRunner`, and
  calls its `_forward_impl`;
- schedules requests the way the C++ assembler lays out a step (1-token decode
  rows, verify rows, prompt rows), with arrivals, chunked prompts, plain rows
  beside verify rows, and drafts forced right or wrong when the scenario asks;
- hands each step's result to the consumer under test: the server callback
  (`serve.make_forward_cb` with `ModelDraftProposer`) or the offline worker
  (`InferenceWorker._prepare_verify_batch` / `_apply_verify_accept`);
- folds the result the way the C++ side does: the serve loop's length cut and
  the scheduler's fold (`tokens_within_output_limit`) when the tree has them
  (M1a), otherwise HEAD's fold (append everything, finish on the flag or the
  limit);
- records per step: each row's emitted tokens and finished flag, the draft
  store, the reject flags and the MTP block's window K/V.

Usage: ``python tests/v4_mtp_accept_driver.py SCENARIO_JSON OUT_PICKLE``.
"""
from __future__ import annotations

import copy
import json
import os
import pickle
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_PY = os.environ.get("TND_ACCEPT_PY") or os.path.join(os.path.dirname(_HERE), "python")
sys.path.insert(0, _PY)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_grad_enabled(False)

import tnd.models.deepseek_v4_runner as v4  # noqa: E402  (before the test helpers)
from tnd.model_runner import GenerationModelRunner  # noqa: E402
from tnd.sampler import Sampler, SamplingParams  # noqa: E402
import tnd.serve as serve  # noqa: E402
from tnd.speculative import ModelDraftProposer  # noqa: E402

sys.path.insert(1, _HERE)
from test_v4_decode_indexer import BS, CFG, VOCAB  # noqa: E402

M1A = hasattr(serve, "finish_verify_rows")


class _Cache:
    num_blocks, block_size = 8, BS
    _flashinfer_runner = None


def build_runner(eos):
    os.environ["TND_V4_MTP"] = "1"
    try:
        torch.manual_seed(0)
        m = v4.V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512,
                             dtype=torch.float32)
    finally:
        os.environ.pop("TND_V4_MTP", None)
    m.set_spec_slot_space(8)
    r = GenerationModelRunner.__new__(GenerationModelRunner)
    r.model, r.kv_cache, r.device = m, _Cache(), torch.device("cpu")
    r._graph_runner, r._use_cuda_graph, r.max_batch_size = None, False, 8
    r._step_plan, r.sampler, r.eos_token_ids = None, Sampler(), list(eos)

    def forward(batch, sp, out_ids=None):
        with torch.inference_mode():
            # as `GenerationModelRunner.forward`: the step's request-slot bind
            # (pre-develop's per-request HCA rings) before the forward
            # (absent on a `tnd` older than the merge, which the subprocess may import)
            bind = getattr(r, "_bind_request_slots", None)
            if bind is not None:
                bind(batch)
            return r._forward_impl(batch, sp, out_ids)
    r.forward = forward
    return r


class Req:
    def __init__(self, spec: dict, slot: int):
        self.rid = int(spec["rid"])
        g = torch.Generator().manual_seed(100 + self.rid)
        self.prompt = torch.randint(0, VOCAB, (int(spec["prompt_len"]),), generator=g).tolist()
        self.arrive = int(spec.get("arrive", 0))
        self.chunk = int(spec.get("chunk", 0))
        self.max_new = int(spec.get("max_new", 0))
        self.ignore_eos = bool(spec.get("ignore_eos", False))
        self.force = spec.get("force", {})           # verify step index -> "a" | "r"
        self.plain = set(spec.get("plain", []))      # verify step indexes run without drafts
        self.slot, self.block = slot, slot + 1
        self.done_prompt = 0
        self.out: list[int] = []
        self.finished = False
        self.n_decode = 0                            # decode rows run so far

    def row(self):
        """(kind, tokens, first position, spec_k) for this step, or None."""
        if self.done_prompt < len(self.prompt):
            n = len(self.prompt) - self.done_prompt
            if self.chunk and self.done_prompt == 0:
                n = min(n, self.chunk)
            return ("prefill", self.prompt[self.done_prompt:self.done_prompt + n],
                    self.done_prompt, 0)
        p = len(self.prompt) + len(self.out) - 1
        if self.n_decode in self.plain:
            return ("plain", [self.out[-1]], p, 0)
        return ("verify", [self.out[-1], 0], p, 1)


def _assembler_order(rows):
    """1-token decode rows, then verify rows, then prompt rows (the assembler's)."""
    return [x for kind in ("plain", "verify", "prefill") for x in rows if x[1][0] == kind]


def _token_arrays(order):
    """The flat per-token arrays and the row offsets of ``order``."""
    ids, pos, sm, qsl = [], [], [], [0]
    for rq, (_, toks, p0, _) in order:
        ps = list(range(p0, p0 + len(toks)))
        ids += toks
        pos += ps
        sm += [rq.block * BS + q % BS for q in ps]
        qsl.append(qsl[-1] + len(toks))
    return {"token_ids": np.array(ids, np.int32), "positions": np.array(pos, np.int32),
            "slot_mapping": np.array(sm, np.int32), "query_start_loc": np.array(qsl, np.int32),
            "sample_indices": np.array(qsl[1:], np.int32) - 1, "num_tokens": len(ids)}


def _request_arrays(order):
    """The per-row arrays that come from the request."""
    reqs = [rq for rq, _ in order]
    return {
        "block_table": np.array([[rq.block] for rq in reqs], np.int32),
        "req_ids": np.array([rq.rid for rq in reqs], np.uint64),
        "req_indices": np.array([rq.slot for rq in reqs], np.int32),
        "spec_slots": np.array([rq.slot for rq in reqs], np.int32),
        "ignore_eos": np.array([rq.ignore_eos for rq in reqs], np.uint8),
    }


def _row_arrays(order):
    """The per-row arrays of ``order``."""
    ends = [r[2] + len(r[1]) for _, r in order]
    return {**_request_arrays(order),
            "seq_lens": np.array(ends, np.int32),
            "spec_k": np.array([r[3] for _, r in order], np.int32),
            "max_seq_len": max(ends)}


def make_batch(rows):
    order = _assembler_order(rows)
    batch = {**_token_arrays(order), **_row_arrays(order)}
    n_dec = sum(1 for _, r in order if r[0] != "prefill")
    batch.update(num_reqs=len(order), num_decodes=n_dec, num_prefills=len(order) - n_dec,
                 num_decode_tokens=int(batch["query_start_loc"][n_dec]),
                 num_spec_rows=sum(1 for _, r in order if r[0] == "verify"))
    return order, batch


def force_drafts(m, order, truth):
    for rq, r in order:
        how = rq.force.get(str(rq.n_decode)) if r[0] == "verify" else None
        if how is None:
            continue
        nxt = truth[rq.rid][len(rq.out)]
        with torch.inference_mode():          # the store is an inference tensor
            m._spec_draft[rq.slot] = nxt if how == "a" else (nxt + 1) % VOCAB


def rows_of(out, n):
    """[(emitted list, finished)] per row, from either result format."""
    fin = np.asarray(out["finished"], dtype=bool)
    em = out.get("emitted_token_ids")
    if em is None:
        return [([int(t)], bool(f)) for t, f in zip(out["tokens"], fin)]
    if isinstance(em, list):
        return [([int(t) for t in em[i]], bool(fin[i])) for i in range(n)]
    off = out["new_token_offsets"]
    return [([int(t) for t in em[off[i]:off[i + 1]]], bool(fin[i])) for i in range(n)]


def _length_cut(rq, emitted):
    """M1a's C++ length cut (`spec_tokens_within_limit`,
    `tokens_within_output_limit`); HEAD's fold had none."""
    if not (M1A and rq.max_new > 0):
        return emitted
    return emitted[:max(rq.max_new - len(rq.out), 1)]


def fold(rq, kind, emitted, finished):
    """The C++ side: the fan-out's length cut and the scheduler's fold."""
    if kind == "prefill" and rq.done_prompt < len(rq.prompt):
        return []                                   # an intermediate chunk emits nothing
    emitted = _length_cut(rq, emitted)
    rq.out += emitted
    rq.finished = finished or (rq.max_new > 0 and len(rq.out) >= rq.max_new)
    return emitted


def sp_dict(sc, first):
    return {"temperature": float(sc.get("temperature", 0.0)), "top_p": 1.0, "top_k": -1,
            "min_p": 0.0, "repetition_penalty": 1.0, "frequency_penalty": 0.0,
            "presence_penalty": 0.0, "max_new_tokens": first.max_new, "seed": -1,
            "logprobs": int(sc.get("logprobs", 0)), "ignore_eos": False}


class ServeConsumer:
    def __init__(self, runner, sc):
        self.cb = serve.make_forward_cb(runner, proposer=ModelDraftProposer(1),
                                        num_spec_tokens=1, eos_token_ids=sc["eos"])
        self.sc = sc

    def step(self, order, batch):
        return self.cb(batch, sp_dict(self.sc, order[0][0]), None)


class WorkerConsumer:
    def __init__(self, runner, sc, reqs):
        from tnd.worker import InferenceWorker
        w = InferenceWorker.__new__(InferenceWorker)
        w._num_spec_tokens, w._fi_verify_one_forward = 1, True
        w._proposer = ModelDraftProposer(1)
        w._tokenizer = types.SimpleNamespace(eos_token_id=list(sc["eos"]))
        w._spec_verify_steps = w._spec_emitted_tokens = w._spec_accepted_tokens = 0
        w._active = {}
        self.w, self.runner, self.sc, self.reqs = w, runner, sc, reqs

    def _active(self, rq):
        a = self.w._active.get(rq.rid)
        if a is None:
            sub = types.SimpleNamespace(
                _tokenized=[rq.prompt],
                effective_params=types.SimpleNamespace(max_new_tokens=rq.max_new))
            a = types.SimpleNamespace(finished=False, submission=sub, prompt_index=0,
                                      output_token_ids=[])
            self.w._active[rq.rid] = a
        a.output_token_ids = list(rq.out)
        return a

    def step(self, order, batch):
        for rq, _ in order:
            self._active(rq)
        meta = self.w._prepare_verify_batch(batch)
        sp = SamplingParams(temperature=float(self.sc.get("temperature", 0.0)),
                            max_new_tokens=order[0][0].max_new)
        out = self.runner.forward(batch, sp, None)
        if meta is not None:
            self.w._apply_verify_accept(batch, out, meta)
        return out


def snapshot(m):
    mtp_layer = len(m.stack.blocks)
    return {"draft": m._spec_draft.clone().numpy(), "reject": m._spec_reject.clone().numpy(),
            "mtp_kv": m._win.pool[mtp_layer].clone().numpy()}


def truth_chains(sc):
    """Each request's greedy chain on a plain (no draft) run: what forced
    drafts are right or wrong against."""
    plain = copy.deepcopy(sc)
    for r in plain["reqs"]:
        r.update(force={}, plain=list(range(400)), max_new=0, arrive=0, ignore_eos=True)
    plain.update(eos=[], steps=int(sc.get("truth_len", 40)), consumer="none")
    trace = run(plain, record=False)
    return trace["outputs"]


def _fold_step(order, out):
    """Fold one step's result into the requests; the trace rows."""
    rows = []
    for (rq, r), (emitted, fin) in zip(order, rows_of(out, len(order))):
        if r[0] == "prefill":
            rq.done_prompt += len(r[1])
        else:
            rq.n_decode += 1
        rows.append((rq.rid, r[0], fold(rq, r[0], emitted, fin), rq.finished))
    return rows


def _consumer(sc, runner, reqs):
    kind = sc.get("consumer", "serve")
    if kind == "serve":
        return ServeConsumer(runner, sc)
    if kind == "worker":
        return WorkerConsumer(runner, sc, reqs)
    return None


def _live(reqs, step):
    return [rq for rq in reqs if rq.arrive <= step and not rq.finished]


def _forward(runner, consumer, order, batch):
    if consumer is None:
        return runner.forward(batch, SamplingParams(temperature=0), None)
    return consumer.step(order, batch)


def run(sc, record=True):
    runner = build_runner(sc["eos"])
    reqs = [Req(r, i) for i, r in enumerate(sc["reqs"])]
    truth = truth_chains(sc) if any(r.force for r in reqs) else {}
    consumer = _consumer(sc, runner, reqs)
    torch.manual_seed(int(sc.get("seed", 1)))
    steps = []
    for step in range(int(sc["steps"])):
        live = _live(reqs, step)
        if not live:
            break
        order, batch = make_batch([(rq, rq.row()) for rq in live])
        force_drafts(runner.model, order, truth)
        out = _forward(runner, consumer, order, batch)
        steps.append({"rows": _fold_step(order, out),
                      **(snapshot(runner.model) if record else {})})
    return {"steps": steps, "outputs": {rq.rid: list(rq.out) for rq in reqs}, "m1a": M1A}


def main():
    sc = json.loads(open(sys.argv[1], encoding="utf-8").read())
    with open(sys.argv[2], "wb") as f:
        pickle.dump(run(sc), f)


if __name__ == "__main__":
    main()
