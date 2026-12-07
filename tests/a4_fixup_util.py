"""Helpers shared by the A4 tests of
the async MTP reserve-for-accept work (phase A4):
tests/test_a4_fixup_cpu.py (the CPU checks, on the tiny V4 of
tests/test_v4_decode_indexer.py) and tests/test_a4_t6_fixup_gpu.py (T6, on the tiny
dummy checkpoint, GPU only).

Terms used here, as the plan defines them:
  * **c**: the request's confirmed count (positions whose KV holds a confirmed token).
  * **Verify row**: one confirmed token at position P plus one draft at P + 1 (K = 1).
  * **Frame**: the request's in-flight row the next row is scheduled behind. Behind a
    **plain frame** (a prompt row) the next row starts at c exactly. Behind a **verify
    frame** it is built at the lower bound c + 1 and moved on the device by the drafts
    the frame accepted (the fix-up).
  * **Host arm**: the sync loop. Each row is built at its true start with its token
    from the host list (what the sync assembler writes). **Fixed arm**: the async loop.
    The row behind a verify frame is built at c + 1 with nothing copied (two zeros, the
    in-flight flag, `row_shift_from_carry` = 1) and the trash block in the column after
    its block list; the model shifts it and feeds group 0 from the last-token store.
  * **Bitwise equal**: the same bytes.

`make_batch` lays a step out the way the C++ assembler does (decode rows first, then
prompt rows; slots from the block-table row; positions from the start). The C++ side
of those fields (flags, trash column, lower-bound start) is checked by the C++ tests
(`AssemblerA4InFlight`, `AssemblerAsyncSpecT9`) and by
`test_a4_fixup_cpu.EngineCoreBatchTest` against the real `_paged_core`.

The comparison helpers are copied from tests/a1_probe_util.py (`_bits`, `tensor_diff`);
nothing here imports the A1 files.
"""
from __future__ import annotations

import contextlib
import dataclasses
import math

import numpy as np
import torch

BS = 128                                    # tokens per KV block (V4 and both dummies)


# ---- bitwise comparison ------------------------------------------------------------

_INT_OF_SIZE = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits(t: torch.Tensor) -> torch.Tensor:
    """``t``'s bytes as an integer tensor of the same shape, so ``!=`` compares bits."""
    t = t.contiguous()
    if t.dtype == torch.bool:
        return t.view(torch.uint8)
    return t.view(_INT_OF_SIZE[t.element_size()])


def tensor_diff(a: torch.Tensor, b: torch.Tensor, axis: int | None = None, unit: int = 1,
                exclude=()) -> dict:
    """``{"equal", "n_diff", "ids"}`` of a bit-for-bit comparison. With ``axis``,
    differences at ids in ``exclude`` (``unit`` entries per id along ``axis``) do not
    count; ``ids`` lists the ids that differ."""
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return {"equal": False, "n_diff": -1, "ids": [],
                "why": f"{tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"}
    neq = _bits(a) != _bits(b)
    if axis is not None and exclude:
        ids = torch.arange(a.shape[axis], device=a.device) // int(unit)
        keep = ~torch.isin(ids, torch.tensor(sorted(exclude), device=a.device, dtype=ids.dtype))
        shape = [1] * a.dim()
        shape[axis] = -1
        neq = neq & keep.view(shape)
    n = int(neq.sum())
    hit = []
    if n and axis is not None:
        per = neq.movedim(axis, 0).reshape(a.shape[axis], -1).any(dim=1)
        hit = sorted({int(i) // int(unit) for i in torch.nonzero(per).flatten().tolist()})[:16]
    return {"equal": n == 0, "n_diff": n, "ids": hit}


def unequal(diffs: dict) -> dict:
    return {k: d for k, d in diffs.items() if not d["equal"]}


# ---- the model state a verify step writes --------------------------------------------

@dataclasses.dataclass
class StateSpec:
    """One compared tensor: name, the live tensor, its block (or slot) axis, entries per
    id along it, and the ids whose differences do not count (trash)."""
    name: str
    tensor: torch.Tensor
    axis: int | None = None
    unit: int = 1
    exclude: tuple = ()


def compared_state(m) -> list:
    """The tensors T6 compares: the window arena, each compressor's accumulators,
    entries, key bits and shadow rows (the indexer lane included), the draft store and
    the reject flags. The trash block and the trash slot do not count."""
    trash, tslot = int(m._trash_block), int(m._spec_trash_slot)
    win = m._win
    # With window planes the pool is the plane store: rows by plane id, and its own
    # trash row (`win.trash`) one past the stages. The scenario's plane ids are the
    # block ids, so the arms' rows line up.
    win_trash = (int(win.trash) // BS,) if getattr(win, "planes", 0) else (trash, trash + 1)
    specs = [StateSpec("window.pool", win.pool, 1, BS, win_trash)]
    for key, c in m._comps.items():
        name = f"comp{key}"
        for leaf in ("m", "l", "acc", "entries"):
            specs.append(StateSpec(f"{name}.{leaf}", getattr(c, leaf), 1, 1, (trash,)))
        keyed = getattr(c, "_indexer_keyed", None)
        if keyed is not None:
            specs.append(StateSpec(f"{name}.keyed", keyed, 0, 1, (trash,)))
        for leaf in ("shadow_m", "shadow_l", "shadow_acc"):
            t = getattr(c, leaf, None)
            if t is not None:
                specs.append(StateSpec(f"{name}.{leaf}", t, 1, 1, (tslot,)))
    specs.append(StateSpec("spec_draft", m._spec_draft, 0, 1, (tslot,)))
    specs.append(StateSpec("spec_reject", m._spec_reject, 0, 1, (tslot,)))
    return specs


def _tensors_of(obj) -> dict:
    return {k: v for k, v in vars(obj).items() if torch.is_tensor(v)}


def restorable(runner) -> list:
    """Every tensor a step can change, for snapshot and restore: each tensor attribute
    of the window store and of every compressor, the model's speculative arrays, the
    select-fault host copy, and the runner's last-token store. Restored in place: a
    captured graph holds the live addresses."""
    m = runner.model
    out = []
    for owner, obj in [("win", m._win)] + [(f"comp{k}", c) for k, c in m._comps.items()]:
        out += [(f"{owner}.{k}", t) for k, t in _tensors_of(obj).items()]
    for k in ("_spec_draft", "_spec_reject", "_spec_shift", "_select_faults_host"):
        t = getattr(m, k, None)
        if t is not None:
            out.append((k, t))
    store = getattr(runner, "_last_token_store", None)
    if store is not None:
        out.append(("last_token_store", store))
    return out


def snapshot(runner) -> dict:
    with torch.inference_mode():
        return {name: t.clone() for name, t in restorable(runner)}


def restore(runner, snap: dict) -> None:
    with torch.inference_mode():
        for name, t in restorable(runner):
            t.copy_(snap[name])
    sync(runner)


def state_of(m) -> dict:
    with torch.inference_mode():
        return {s.name: s.tensor.clone() for s in compared_state(m)}


def diff_state(m, a: dict, b: dict) -> dict:
    return {s.name: tensor_diff(a[s.name], b[s.name], s.axis, s.unit, s.exclude)
            for s in compared_state(m)}


def sync(runner) -> None:
    dev = torch.device(runner.device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ---- one step laid out as the assembler lays it out ----------------------------------


@dataclasses.dataclass
class Row:
    """One row of a step. ``req``: the scheduler's request index (the last-token store
    key); ``slot``: the spec slot; ``blocks``: the request's block list at this step;
    ``start``: the first position; ``tokens``: the host tokens of the row (zeros where
    the assembler had nothing to copy); ``spec_k``: 1 for a verify row. ``in_flight``,
    ``shift``: the assembler's `row_token_in_flight` and `row_shift_from_carry`."""
    req: int
    slot: int
    blocks: list
    start: int
    tokens: list
    spec_k: int = 0
    in_flight: int = 0
    shift: int = 0


def blocks_for(count: int) -> int:
    return -(-int(count) // BS)


def _bt_row(r: Row, cols: int, stale: int, trash: int | None) -> list:
    """The request's list, then (async verify row) the trash block, then ``stale``: the
    assembler does not clear the columns past the list."""
    row = list(r.blocks)
    if trash is not None and r.spec_k > 0 and len(row) < cols:
        row.append(int(trash))
    return row + [int(stale)] * (cols - len(row))


def _plane_row(r: Row, cols: int) -> list:
    """The window-plane table row (`write_plane_table_row`): every listed block holds
    the plane with its own id, -1 past the list. The C++ hold rule gives planes to the
    blocks of a row's window range only; a superset changes nothing the step reads."""
    return list(r.blocks) + [-1] * (cols - len(r.blocks))


def _layout(rows, keep_order: bool):
    """Batch order: the assembler's (verify rows first) or the rows as given (F4: a
    mapping that indexes by position instead of through the verify mask fails there)."""
    if keep_order:
        return list(rows)
    return [r for r in rows if r.spec_k > 0] + [r for r in rows if r.spec_k == 0]


def _regions(order, qsl, keep_order: bool) -> dict:
    """The region counts. A given order has no decode region the model may slice: every
    row is in the prefill region, verify rows found through ``spec_k`` alone."""
    if keep_order:
        return {"num_decodes": 0, "num_prefills": len(order), "num_decode_tokens": 0,
                "num_spec_rows": 0}
    nd = sum(1 for r in order if r.spec_k > 0)
    return {"num_decodes": nd, "num_prefills": len(order) - nd,
            "num_decode_tokens": int(qsl[nd]), "num_spec_rows": nd}


def make_batch(rows, *, cols: int, stale: int, trash: int | None = None,
               async_spec: bool = False, keep_order: bool = False, planes: bool = False,
               max_seq_len: int | None = None) -> dict:
    """A step dict as the C++ bridge hands it to the model runner. ``async_spec``: an
    async verify step (the trash column, `row_shift_from_carry`, `row_token_in_flight`,
    and `max_seq_len` at each shifted row's upper end). ``planes``: a window-plane
    table. ``max_seq_len``: force the step's value (the host arm of the limit case)."""
    order = _layout(rows, keep_order)
    ids, pos, slots, qsl, bts, ends = [], [], [], [0], [], []
    upper = 0
    for r in order:
        bt = _bt_row(r, cols, stale, trash if async_spec else None)
        ps = list(range(r.start, r.start + len(r.tokens)))
        ids += [int(t) for t in r.tokens]
        pos += ps
        slots += [bt[p // BS] * BS + p % BS for p in ps]
        qsl.append(qsl[-1] + len(ps))
        bts.append(bt)
        ends.append(r.start + len(ps))
        upper = max(upper, ends[-1] + (r.spec_k if r.shift else 0))
    n = len(order)
    batch = {
        "token_ids": np.array(ids, np.int32), "positions": np.array(pos, np.int32),
        "slot_mapping": np.array(slots, np.int32), "query_start_loc": np.array(qsl, np.int32),
        "sample_indices": np.array(qsl[1:], np.int32) - 1,
        "block_table": np.array(bts, np.int32), "seq_lens": np.array(ends, np.int32),
        "req_ids": np.array([100 + r.req for r in order], np.uint64),
        "req_indices": np.array([r.req for r in order], np.int32),
        "spec_slots": np.array([r.slot for r in order], np.int32),
        "spec_k": np.array([r.spec_k for r in order], np.int32),
        "ignore_eos": np.ones(n, np.uint8),
        "num_reqs": n, "num_tokens": len(ids),
        "max_seq_len": max(upper, max(ends)) if max_seq_len is None else int(max_seq_len),
        **_regions(order, qsl, keep_order),
    }
    if planes:
        batch["window_plane_table"] = np.array([_plane_row(r, cols) for r in order], np.int32)
    if async_spec:
        batch["row_token_in_flight"] = np.array([r.in_flight for r in order], np.uint8)
        batch["row_shift_from_carry"] = np.array([r.shift for r in order], np.uint8)
    return batch, order


def flat_rows(order) -> list:
    """The flat logits rows a step's result defines: both rows of every verify row, the
    last row of every other row. `_forward_paged` leaves the others unwritten."""
    out, lo = [], 0
    for r in order:
        n = len(r.tokens)
        out += list(range(lo, lo + n)) if r.spec_k > 0 else [lo + n - 1]
        lo += n
    return out


# ---- the scenario both test files run --------------------------------------------------

@dataclasses.dataclass
class Req:
    """A request of the scenario: index, spec slot, prompt, its blocks (owned for the
    whole scenario; the list a step hands over is the first ``blocks_for(count)``)."""
    req: int
    slot: int
    prompt: list
    blocks: list


def prompt_tokens(n: int, seed: int, lo: int, hi: int) -> list:
    g = torch.Generator().manual_seed(int(seed))
    return torch.randint(lo, hi, (int(n),), generator=g).tolist()


def prompt_row(q: Req) -> Row:
    return Row(q.req, q.slot, q.blocks[:blocks_for(len(q.prompt))], 0, list(q.prompt))


def plain_frame_row(q: Req, tok: int, *, async_spec: bool) -> Row:
    """The first verify row after a one-row prompt: start c = prompt length, exact. The
    sync loop copies group 0 from the host; the async loop finds nothing to copy (the
    token is in flight) and reads it from the store. Reservation: span 1 + K = 2."""
    c = len(q.prompt)
    tokens = [0, 0] if async_spec else [int(tok), 0]
    return Row(q.req, q.slot, q.blocks[:blocks_for(c + 2)], c, tokens, 1,
               in_flight=int(async_spec))


def verify_frame_row(q: Req, c: int, gain: int, tok: int, *, async_spec: bool) -> Row:
    """The row after a verify frame at c, c + 1 that kept ``gain`` tokens. Sync: start
    c + gain, group 0 the last kept token, list for that row. Async: built at c + 1,
    nothing copied, flagged, list reserved for span 2 + 2K = 4 from c."""
    if async_spec:
        return Row(q.req, q.slot, q.blocks[:blocks_for(c + 4)], c + 1, [0, 0], 1,
                   in_flight=1, shift=1)
    s = c + int(gain)
    return Row(q.req, q.slot, q.blocks[:blocks_for(s + 2)], s, [int(tok), 0], 1)


class Recorder:
    """Wraps the model's ``forward`` (instance attribute) and keeps a device clone of
    each call's result and the call's ``num_decodes``. A step the runner splits
    (`GenerationModelRunner._forward_overlap`) makes two calls; `step_logits` joins them."""

    def __init__(self, model):
        self.m, self.calls = model, []
        self._orig = model.forward

    def __enter__(self):
        def fwd(*a, **kw):
            out = self._orig(*a, **kw)
            self.calls.append({"logits": out.detach().clone(),
                               "num_decodes": int(kw.get("num_decodes", 0) or 0)})
            return out
        self.m.forward = fwd
        return self

    def __exit__(self, *exc):
        self.m.__dict__.pop("forward", None)
        return False


def step_logits(calls: list, batch: dict) -> torch.Tensor:
    """The step's logits in the flat layout of the whole step (`flat_rows` indexes it).

    A whole step is one model call with ``num_tokens`` rows. A mixed step the runner
    splits (`_forward_overlap`) is two calls: the decode half, whose call has
    ``num_decodes`` > 0 and holds the verify rows, and the prompt half. The decode
    half's rows come first in the step's layout, whatever order the halves were
    enqueued in, so the join is told apart by ``num_decodes`` and not by call order."""
    nt, ndt = int(batch["num_tokens"]), int(batch.get("num_decode_tokens", 0) or 0)
    if len(calls) == 1:
        assert calls[0]["num_decodes"] == int(batch["num_decodes"]), (
            f"one call with num_decodes {calls[0]['num_decodes']}, the step has {batch['num_decodes']}")
        out = calls[0]["logits"]
    else:
        dec = [c for c in calls if c["num_decodes"] > 0]
        pf = [c for c in calls if c["num_decodes"] == 0]
        assert len(calls) == 2 and len(dec) == 1 and len(pf) == 1, (
            f"a split step makes one decode call and one prompt call; got "
            f"{[(c['num_decodes'], tuple(c['logits'].shape)) for c in calls]}")
        assert int(dec[0]["logits"].shape[0]) == ndt, (
            f"decode half {tuple(dec[0]['logits'].shape)}, num_decode_tokens {ndt}")
        out = torch.cat([dec[0]["logits"], pf[0]["logits"]], dim=0)
    assert int(out.shape[0]) == nt, f"step logits {tuple(out.shape)}, num_tokens {nt}"
    return out


class VerifyInputSpy:
    """Records what `_decode_pairs` hands the replay or the eager forward: the
    group-major positions and slots after any fix-up, and which graph ran. Wraps
    `_VerifyGraphs.run` (when the model has graphs) and `_verify_rows` (the eager
    forward, and the body of any capture)."""

    def __init__(self, model):
        self.m, self.calls = model, []

    def __enter__(self):
        m, calls = self.m, self.calls
        graphs = getattr(m, "_verify_graphs", None)
        rows_fn = m._verify_rows

        def spy_rows(ids0, pos_g, sl_g, bt1, *a, **kw):
            calls.append({"kind": "eager", "ids0": ids0.clone(), "pos_g": pos_g.clone(),
                          "sl_g": sl_g.clone(), "bt1": bt1.clone()})
            return rows_fn(ids0, pos_g, sl_g, bt1, *a, **kw)
        m._verify_rows = spy_rows
        if graphs is not None:
            run = graphs.run

            def spy_run(model, B, ids0, pos_g, sl_g, bt1, *a, kmax=None, **kw):
                Bb = graphs.bucket_for(B)
                key = (Bb, None if kmax is None else int(kmax))
                r0 = graphs.replays
                calls.append({"kind": "graph", "key": key, "ids0": ids0.clone(),
                              "pos_g": pos_g.clone(), "sl_g": sl_g.clone(),
                              "bt1": bt1.clone(), "graph_id": id(graphs._graphs.get(key))})
                out = run(model, B, ids0, pos_g, sl_g, bt1, *a, kmax=kmax, **kw)
                calls[-1]["graph_id_after"] = id(graphs._graphs.get(key))
                calls[-1]["replays"] = graphs.replays - r0
                return out
            graphs.run = spy_run
        self._graphs = graphs
        return self

    def __exit__(self, *exc):
        self.m.__dict__.pop("_verify_rows", None)
        if self._graphs is not None:
            self._graphs.__dict__.pop("run", None)
        return False


def first_bad(diffs: dict) -> str:
    bad = unequal(diffs)
    return "" if not bad else f"{len(bad)} unequal: {dict(list(bad.items())[:4])}"


def nan_safe_max(a: torch.Tensor, b: torch.Tensor) -> float:
    d = (a.double() - b.double()).abs()
    return float(torch.nan_to_num(d, nan=math.inf).max()) if d.numel() else 0.0


def select_faults(m) -> list:
    """The indexer lane's select-fault counters on the host (read after the arm's
    sync), or [] for a model with no indexer lane."""
    lane = (getattr(m, "_comps", None) or {}).get("index")
    with torch.inference_mode():
        return [] if lane is None else [int(v) for v in lane.select_faults.tolist()]


# ---- the A4 scenario: host-built against fixed-up inputs --------------------------------

@dataclasses.dataclass
class Arm:
    """What one arm left: the logits rows of steps N and N+1 that the result defines,
    the inputs `_decode_pairs` handed the forward at N+1 (and at N), the compared state
    after N+1, the shift carry after N, the accept counts the host saw (host arm), the
    select-fault counters after N+1, and whether step N was still pending on the device
    when the enqueue of step N+1 returned (fixed arm; None where nothing can tell)."""
    logits_n: torch.Tensor
    logits_n1: torch.Tensor
    verify_in: list
    state: dict
    carry_after_n: list
    gains: list | None = None
    faults: list = dataclasses.field(default_factory=list)
    verify_in_n: list = dataclasses.field(default_factory=list)
    pending: bool | None = None
    msl_n1: int = 0
    diag: dict | None = None
    prefills: list = dataclasses.field(default_factory=list)
    calls: list = dataclasses.field(default_factory=list)      # model calls of N, N+1


#: Step N+1's row order per layout. R1, R2: verify behind step N's verify frame; R3:
#: verify behind its prompt's plain frame; R4, R5: prompts. Outside the assembler's
#: layout step N is reordered too (R3's prompt first, `Scenario.rows_n`).
LAYOUTS = {
    "assembler": ("R1", "R2", "R3", "R4"),
    "not_first": ("R4", "R1", "R2", "R3"),
    "middle": ("R4", "R1", "R2", "R3", "R5"),
}


class Scenario:
    """Steps A, N and N+1 of up to five requests, run by the host arm and by the fixed
    arm from one snapshot.

    * Step A: the prompts of R1 and R2 (lengths ``l1``, ``l2``).
    * Step N: R1 and R2 verify behind their prompt's plain frame; R3's prompt.
    * Step N+1 (``layout``, `LAYOUTS`): R1 and R2 verify behind step N's verify frame
      (the rows the fix-up moves); R3 verify behind its plain frame; R4 (and R5) prompts.

    ``io`` supplies the runner calls: ``sync(batch)`` (the sync loop's forward,
    materialised result), ``launch(batch, slot)``, ``collect(slot)``, and for the async
    order ``hold()`` (keep the device busy before step N), ``mark()`` (an event after
    step N) and ``pending(ev)`` (is it still pending?). Drafts at step N are forced: an
    accept puts the main model's own next token (``emitted[0]``, read by a probe run)
    into the draft store, a reject puts another token there.

    Blocks are handed out from ``first_block`` on, enough for each request's last row.
    ``stale`` (default: the trash id) fills the block-table columns past each list in
    both arms, so the arms differ only in the rows' positions, slots, tokens and flags;
    the C++ tests pin what the real assembler leaves there (A4 review F8)."""

    def __init__(self, runner, io, *, l1: int, l2: int, vocab: tuple, cols: int, sp,
                 first_block: int = 1, stale: int | None = None, planes: bool = False):
        self.r, self.io, self.cols, self.sp, self.planes = runner, io, cols, sp, planes
        self.m = runner.model
        lo, hi = vocab
        self.vocab_hi = hi
        lens = {1: l1, 2: l2, 3: 40, 4: 30, 5: 20}
        need = {1: l1 + 4, 2: l2 + 4, 3: 42, 4: 30, 5: 20}
        self.q, nxt = {}, int(first_block)
        for i in (1, 2, 3, 4, 5):
            k = blocks_for(need[i])
            self.q[i] = Req(i, 5 - i, prompt_tokens(lens[i], 10 + i, lo, hi),
                            list(range(nxt, nxt + k)))
            nxt += k
        self.last_block = nxt - 1
        self.stale = stale

    # -- batches --
    def _batch(self, rows, async_spec: bool, *, keep_order=False, max_seq_len=None):
        t = getattr(self.m, "_trash_block", None)     # None before the first forward
        t = None if t is None else int(t)
        stale = self.stale if self.stale is not None else (t if t is not None else 0)
        return make_batch(rows, cols=self.cols, stale=stale, trash=t, async_spec=async_spec,
                          keep_order=keep_order, planes=self.planes, max_seq_len=max_seq_len)

    def step_a(self) -> dict:
        """Launch and collect the two prompts (the store gets their sampled tokens);
        return their tokens by request."""
        batch, order = self._batch([prompt_row(self.q[1]), prompt_row(self.q[2])], True)
        self.io.launch(batch, 0)
        out = self.io.collect(0)
        self.t0 = {r.req: int(t) for r, t in zip(order, out["tokens"])}
        return self.t0

    def rows_n(self, async_spec: bool, layout: str = "assembler"):
        """Step N. In a layout other than the assembler's, R3's prompt row comes first,
        so step N's store write (which feeds step N+1) must map verify rows through the
        mask (review F4)."""
        q, t0 = self.q, self.t0
        rows = [plain_frame_row(q[1], t0[1], async_spec=async_spec),
                plain_frame_row(q[2], t0[2], async_spec=async_spec), prompt_row(q[3])]
        return rows if layout == "assembler" else rows[2:] + rows[:2]

    def batch_n(self, async_spec: bool, layout: str = "assembler"):
        return self._batch(self.rows_n(async_spec, layout), async_spec,
                           keep_order=layout != "assembler")

    def rows_n1(self, async_spec: bool, gains: dict, toks: dict, t3: int, layout: str):
        q = self.q
        rows = {f"R{i}": verify_frame_row(q[i], len(q[i].prompt), gains[i], toks[i],
                                          async_spec=async_spec) for i in (1, 2)}
        rows["R3"] = plain_frame_row(q[3], t3, async_spec=async_spec)
        rows["R4"], rows["R5"] = prompt_row(q[4]), prompt_row(q[5])
        return [rows[k] for k in LAYOUTS[layout]]

    def batch_n1(self, async_spec: bool, gains: dict, toks: dict, t3: int,
                 layout: str = "assembler", max_seq_len=None):
        return self._batch(self.rows_n1(async_spec, gains, toks, t3, layout), async_spec,
                           keep_order=layout != "assembler", max_seq_len=max_seq_len)

    # -- drafts --
    def set_drafts(self, drafts: dict) -> None:
        with torch.inference_mode():
            for i, d in drafts.items():
                self.m._spec_draft[self.q[i].slot] = int(d)
        sync(self.r)

    def probe_emitted0(self, start: dict) -> dict:
        """``emitted[0]`` of R1 and R2 at step N (the main model's argmax after the
        confirmed token), from a host-arm run of step N."""
        restore(self.r, start)
        batch, _ = self._batch(self.rows_n(False), False)
        out = self.io.sync(batch)
        return {1: int(out["spec_emitted"][0][0]), 2: int(out["spec_emitted"][1][0])}

    def drafts_for(self, e0: dict, plan: dict) -> dict:
        """``plan``: request -> "a" (accept) or "r" (reject)."""
        return {i: e0[i] if plan[i] == "a" else (e0[i] + 1) % self.vocab_hi for i in plan}

    def _carry_of(self, shift) -> list:
        with torch.inference_mode():
            return [] if shift is None else [int(shift[self.q[i].slot]) for i in (1, 2)]

    # -- the arms --
    def host_arm(self, start: dict, drafts: dict, *, layout: str = "assembler",
                 max_seq_len=None) -> Arm:
        """The sync loop. ``max_seq_len`` forces step N+1's value (the limit case)."""
        restore(self.r, start)
        self.set_drafts(drafts)
        bn, on = self.batch_n(False, layout)
        with Recorder(self.m) as rec_n, VerifyInputSpy(self.m) as spy_n:
            out = self.io.sync(bn)
        row = {int(x): k for k, x in enumerate(np.asarray(out["req_indices"]))}
        gains = {i: int(out["accepted_counts"][row[i]]) for i in (1, 2)}
        em = out["spec_emitted"]
        toks = {i: int(em[row[i]][gains[i] - 1]) for i in (1, 2)}
        t3 = int(out["tokens"][row[3]])
        carry_n = self._carry_of(self.m._spec_shift)
        bn1, on1 = self.batch_n1(False, gains, toks, t3, layout, max_seq_len)
        with Recorder(self.m) as rec, VerifyInputSpy(self.m) as spy:
            self.io.sync(bn1)
        sync(self.r)
        arm = Arm(step_logits(rec_n.calls, bn)[flat_rows(on)],
                  step_logits(rec.calls, bn1)[flat_rows(on1)], spy.calls, state_of(self.m),
                  carry_n, [gains[1], gains[2]], select_faults(self.m), spy_n.calls,
                  None, int(bn1["max_seq_len"]))
        arm.calls = [len(rec_n.calls), len(rec.calls)]
        return arm

    def fixed_arm(self, start: dict, drafts: dict, *, edit_n1=None, between=None,
                  layout: str = "assembler") -> Arm:
        """The async loop: launch N, launch N+1, collect N, collect N+1, with no host
        wait between the two launches (A4 review F3). ``io.hold()`` first
        keeps the device busy, so step N is still queued while the host enqueues step
        N+1; ``pending`` records whether it was. The carry after step N is a device
        clone taken between the launches and read after the collects. ``edit_n1(batch)``:
        change step N+1's batch (a control); ``between()``: run between the launches."""
        restore(self.r, start)
        self.set_drafts(drafts)
        bn, on = self.batch_n(True, layout)
        nothing = {1: 1, 2: 1}
        bn1, on1 = self.batch_n1(True, nothing, {1: 0, 2: 0}, 0, layout)
        if edit_n1 is not None:
            edit_n1(bn1)
        self.io.hold()
        with Recorder(self.m) as rec_n, VerifyInputSpy(self.m) as spy_n:
            self.io.launch(bn, 0)
        ev_n = self.io.mark()
        with torch.inference_mode():
            shift_n = None if self.m._spec_shift is None else self.m._spec_shift.clone()
        if between is not None:
            between()
        with Recorder(self.m) as rec, VerifyInputSpy(self.m) as spy:
            self.io.launch(bn1, 1)
        pending = self.io.pending(ev_n)
        self.io.collect(0)
        self.io.collect(1)
        sync(self.r)
        arm = Arm(step_logits(rec_n.calls, bn)[flat_rows(on)],
                  step_logits(rec.calls, bn1)[flat_rows(on1)], spy.calls, state_of(self.m),
                  self._carry_of(shift_n), None, select_faults(self.m), spy_n.calls,
                  pending, int(bn1["max_seq_len"]),
                  getattr(self.io, "diag", lambda: None)())
        arm.calls = [len(rec_n.calls), len(rec.calls)]
        return arm

    # -- the verify-only chain (steps the serve loop launches behind an in-flight step) --
    #
    # `ServeLoop::step_once_async` launches a step while the previous one is still on the
    # GPU only when it has no prompt row (`batch_.num_prefills == 0`); a step with prompt
    # rows is launched after the previous step is collected. Steps N and N+1 below hold
    # only R1's and R2's verify rows, so they are the shape the serve loop overlaps.
    #
    # * Step N-1: R1, R2 verify behind their prompt's plain frame, at c0 (exact). Launched
    #   and collected before the hold (it may stand for anything the loop ran before).
    # * Step N: R1, R2 behind N-1's verify frame. The async loop schedules N before N-1's
    #   fold, so it builds the row at c0 + 1 and the fix-up moves it by N-1's carry: the
    #   frame of step N+1 is itself a moved row.
    # * Step N+1: R1, R2 behind N's verify frame. N-1 is folded by then (c1 = c0 + gain at
    #   N-1); the row is built at c1 + 1 and moved by N's carry.
    # ``plan``: request -> (outcome at N-1, outcome at N), each "a" or "r".

    def _chain_n1_rows(self, async_spec: bool):
        q, t0 = self.q, self.t0
        return [plain_frame_row(q[i], t0[i], async_spec=async_spec) for i in (1, 2)]

    def _host_step(self, rows, layout_keep=False):
        bn, order = self._batch(rows, False, keep_order=layout_keep)
        with Recorder(self.m) as rec, VerifyInputSpy(self.m) as spy:
            out = self.io.sync(bn)
        row = {int(x): k for k, x in enumerate(np.asarray(out["req_indices"]))}
        gains = {i: int(out["accepted_counts"][row[i]]) for i in (1, 2)}
        toks = {i: int(out["spec_emitted"][row[i]][gains[i] - 1]) for i in (1, 2)}
        e0 = {i: int(out["spec_emitted"][row[i]][0]) for i in (1, 2)}
        return {"batch": bn, "order": order, "logits": step_logits(rec.calls, bn),
                "calls": len(rec.calls), "spy": spy.calls, "gains": gains, "toks": toks,
                "e0": e0}

    def _chain_host_rows(self, step: str, g_a: dict, toks: dict, g_b=None):
        """Host-built rows: step N at c0 + gA, step N+1 at c0 + gA + gB."""
        q, out = self.q, []
        for i in (1, 2):
            c = len(q[i].prompt) + (0 if step == "N" else g_a[i])
            gain = g_a[i] if step == "N" else g_b[i]
            out.append(verify_frame_row(q[i], c, gain, toks[i], async_spec=False))
        return out

    def chain_drafts(self, start: dict, plan: dict) -> tuple:
        """``(drafts at N-1, drafts at N)`` that force ``plan``: a probe runs the host arm
        to step N to learn each request's ``emitted[0]`` there."""
        restore(self.r, start)
        e_a = self._host_step(self._chain_n1_rows(False))["e0"]
        d_a = self.drafts_for(e_a, {i: plan[i][0] for i in (1, 2)})
        restore(self.r, start)
        self.set_drafts(d_a)
        s_a = self._host_step(self._chain_n1_rows(False))
        s_b = self._host_step(self._chain_host_rows("N", s_a["gains"], s_a["toks"]))
        return d_a, self.drafts_for(s_b["e0"], {i: plan[i][1] for i in (1, 2)})

    def chain_host_arm(self, start: dict, drafts: tuple) -> Arm:
        restore(self.r, start)
        self.set_drafts(drafts[0])
        s_a = self._host_step(self._chain_n1_rows(False))
        self.set_drafts(drafts[1])
        s_n = self._host_step(self._chain_host_rows("N", s_a["gains"], s_a["toks"]))
        s_n1 = self._host_step(self._chain_host_rows("N1", s_a["gains"], s_n["toks"],
                                                     s_n["gains"]))
        sync(self.r)
        arm = Arm(s_n["logits"][flat_rows(s_n["order"])],
                  s_n1["logits"][flat_rows(s_n1["order"])], s_n1["spy"], state_of(self.m),
                  self._carry_of(self.m._spec_shift),
                  [s_a["gains"][1], s_a["gains"][2], s_n["gains"][1], s_n["gains"][2]],
                  select_faults(self.m), s_n["spy"], None, int(s_n1["batch"]["max_seq_len"]))
        arm.prefills = [int(s_n["batch"]["num_prefills"]), int(s_n1["batch"]["num_prefills"])]
        arm.calls = [s_n["calls"], s_n1["calls"]]
        return arm

    def chain_fixed_arm(self, start: dict, drafts: tuple, gains_a: dict, *,
                        during_n1=None) -> Arm:
        """Launch and collect N-1; then hold the device, launch N, launch N+1 (inside
        ``during_n1``, a context manager: the planted-wait control), and only then collect
        N and N+1. ``gains_a``: the gains at N-1 (the scheduler knows them after N-1's
        fold, before it schedules N+1)."""
        restore(self.r, start)
        self.set_drafts(drafts[0])
        ba, _ = self._batch(self._chain_n1_rows(True), True)
        self.io.launch(ba, 0)
        self.io.collect(0)
        self.set_drafts(drafts[1])
        q = self.q
        rows_n = [verify_frame_row(q[i], len(q[i].prompt), 0, 0, async_spec=True)
                  for i in (1, 2)]
        rows_n1 = [verify_frame_row(q[i], len(q[i].prompt) + gains_a[i], 0, 0,
                                    async_spec=True) for i in (1, 2)]
        bn, on = self._batch(rows_n, True)
        bn1, on1 = self._batch(rows_n1, True)
        self.io.hold()
        with Recorder(self.m) as rec_n, VerifyInputSpy(self.m) as spy_n:
            self.io.launch(bn, 1)
        ev_n = self.io.mark()
        with torch.inference_mode():
            shift_n = self.m._spec_shift.clone()
        ctx = during_n1() if during_n1 is not None else contextlib.nullcontext()
        with ctx, Recorder(self.m) as rec, VerifyInputSpy(self.m) as spy:
            self.io.launch(bn1, 0)
        pending = self.io.pending(ev_n)
        self.io.collect(1)
        self.io.collect(0)
        sync(self.r)
        arm = Arm(step_logits(rec_n.calls, bn)[flat_rows(on)],
                  step_logits(rec.calls, bn1)[flat_rows(on1)], spy.calls, state_of(self.m),
                  self._carry_of(shift_n), None, select_faults(self.m), spy_n.calls,
                  pending, int(bn1["max_seq_len"]), getattr(self.io, "diag", lambda: None)())
        arm.prefills = [int(bn["num_prefills"]), int(bn1["num_prefills"])]
        arm.calls = [len(rec_n.calls), len(rec.calls)]
        return arm

    def poison_carry(self, values: dict):
        """A `between` control: overwrite R1's and R2's carry after step N's write."""
        def go():
            with torch.inference_mode():
                for i, v in values.items():
                    self.m._spec_shift[self.q[i].slot] = int(v)
        return go


def compare_arms(m, host: Arm, fixed: Arm) -> dict:
    """``{what: diff}`` over logits of both steps, the verify inputs of step N+1 and the
    compared state."""
    out = {"logits_n": tensor_diff(host.logits_n, fixed.logits_n),
           "logits_n1": tensor_diff(host.logits_n1, fixed.logits_n1)}
    for k in ("ids0", "pos_g", "sl_g"):
        out[f"verify.{k}"] = tensor_diff(host.verify_in[-1][k], fixed.verify_in[-1][k])
        if host.verify_in_n and fixed.verify_in_n:
            out[f"verify_n.{k}"] = tensor_diff(host.verify_in_n[-1][k], fixed.verify_in_n[-1][k])
    out.update(diff_state(m, host.state, fixed.state))
    return out


def zero_key(key: str):
    """An `edit_n1` control: zero the per-row array ``key`` of the step."""
    def edit(batch):
        batch[key] = np.zeros_like(batch[key])
    return edit


def limit_lengths(limit: int) -> tuple:
    """``(l1, l2)`` past the selecting limit: c = B - 3 and B - 2, where B is the first
    block boundary with B - 3 > ``limit``. R1's rows land on B-2/B-1 (reject) or
    B-1/B (accept, across B); R2's on B-1/B (reject, across) or B/B+1 (accept). For
    limit 515 and block 128: c = 637, 638 around 640."""
    b = -(-(int(limit) + 1) // BS) * BS
    while b - 3 <= int(limit):
        b += BS
    return b - 3, b - 2


def edge_lengths(limit: int) -> tuple:
    """``(l1, l2)`` at the limit: c = limit - 3 for both, so a rejected frame's row runs
    at limit-2, limit-1 (true context ``limit``) while the async row's upper end is
    limit + 1. Only the upper end moves the step onto the selecting graph."""
    return int(limit) - 3, int(limit) - 3


# ---- A5: the served loop's order over the real scheduler -------------------------------
#
# Phase A5 (plan §5, §7 A5): the accept result reaches the host on the async loop, the
# EOS rule runs at collect, and the C++ loop folds every step in the ragged form.
# `ServedLoop` drives the order of `ServeLoop::step_once` (sync) or
# `ServeLoop::step_once_async` (async) over the real scheduler and assembler
# (`_paged_core.EngineCore`) and serve.py's real callbacks (`make_forward_cb`: the sync
# `forward_cb`, or its `launch` / `collect`), with the fan-out of serve_loop.cpp written
# out in Python: the length cut (`spec_tokens_within_limit`), no token for an
# intermediate prompt chunk, the fold in the ragged form. The C++ fan-out and fold
# themselves are pinned by tests/test_serve_loop_async_accept.cpp.
#
# The dict handed to the callbacks is ONE object reused every step, with ONE per-row
# `ignore_eos` buffer overwritten in place, as the C++ bridge does
# (forward_bridge.cpp `BatchDictCache`). Its other arrays are views of the assembler's
# buffers, which the next `step_begin` overwrites. So whatever `collect` reads of step
# k-1 after step k was launched, it must have copied at launch.


@dataclasses.dataclass
class Job:
    """One request: its prompt, ``max_new_tokens``, whether it ignores EOS, and its
    ``min_tokens`` floor (an EOS finish below it is cleared, as serve_loop.cpp does; the
    scheduler gets it as ``eos_floor``)."""
    prompt: list
    max_new: int
    ignore_eos: bool = False
    min_tokens: int = 0


@contextlib.contextmanager
def forced_accept(counts: dict):
    """Make the tiny model accept about half of its drafts, deterministically.

    The tiny V4's MTP head almost never guesses the main model's token, so a natural
    run would fold one token per verify row and never exercise a two-token fold.
    Here a verify row whose group-0 token (the confirmed token it feeds) is even is
    accepted as if its draft had been the main model's own token. Only the accept test
    is patched: the emitted tokens are the main model's argmax as always, the KV holds
    what the forward wrote, and both loops run the same patched model, so their tokens
    must still agree. ``counts``: ``{1: rows that kept 1 token, 2: rows that kept 2}``,
    added to as rows are decided."""
    from tnd.models.deepseek_v4_runner import V4ForCausalLM as V4
    real = V4._verify_accept

    def patched(self, a, token_ids, groups, b0g, slots):
        if groups == 1:
            return real(self, a, token_ids, groups, b0g, slots)
        bg = b0g.shape[0]
        ids = token_ids.view(-1)
        d = torch.where(ids[:bg] % 2 == 0, a[:bg].to(ids.dtype), ids[bg:])
        out = real(self, a, torch.cat([ids[:bg], d]), groups, b0g, slots)
        for g in self._spec_last_accept[0].tolist():
            counts[int(g)] = counts.get(int(g), 0) + 1
        return out

    V4._verify_accept = patched
    try:
        yield counts
    finally:
        V4._verify_accept = real


class ServedLoop:
    """One run of ``jobs`` through the serve loop's order (see the section header).

    ``eos``: the EOS ids the callbacks honour (None: no EOS). Request k has engine id
    k + 1. After `run`: ``streams[k]`` the tokens streamed to request k, ``finished``
    the ids the engine finished, ``launch_rows`` per launched step its request ids in
    batch order (async only)."""

    def __init__(self, pc, runner, jobs, *, async_loop: bool, eos=None, trash: int,
                 num_blocks: int, max_tokens: int, max_blocks: int = 4, seqs: int = 8):
        from tnd.serve import make_forward_cb
        from tnd.speculative import ModelDraftProposer
        self.jobs, self.async_loop = jobs, async_loop
        e = self.e = pc.EngineCore(num_blocks, BS, seqs, max_tokens, max_blocks, False)
        if async_loop:
            e.set_spec_overlap_ok(True)
            e.set_trash_block(int(trash))
            e.set_overlap_mode(True)
        for k, j in enumerate(jobs):
            e.add_request(k + 1, np.asarray(j.prompt, np.int32), j.max_new, num_spec_tokens=1,
                          eos_floor=0 if j.ignore_eos else j.min_tokens)
        self.cb = make_forward_cb(runner, ModelDraftProposer(1), 1, eos_token_ids=eos)
        self.sp = {"temperature": 0.0}
        self.bridge: dict = {}
        self.ignore = np.zeros(seqs, np.uint8)
        self.streams = {k: [] for k in range(len(jobs))}
        self.live = set(range(1, len(jobs) + 1))
        self.finished: list = []
        self.launch_rows: list = []
        self.pairs: list = []          # (request k, stream index) of every row that kept 2
        self.marked_rids: list = []    # async: the request of each row mark_cut was given

    # -- the bridge dict, reused --
    def _fill(self, b: dict) -> dict:
        n = int(b["num_reqs"])
        self.bridge.clear()
        self.bridge.update(b)
        for i, rid in enumerate(np.asarray(b["req_ids"])[:n]):
            self.ignore[i] = 1 if self.jobs[int(rid) - 1].ignore_eos else 0
        self.bridge["ignore_eos"] = self.ignore[:n]
        return self.bridge

    def _no_emit(self, b: dict) -> set:
        """Rows of an intermediate prompt chunk (the scheduler's emits_token == 0):
        the row ends before the end of the bare prompt."""
        n = int(b["num_reqs"])
        qsl, pos = np.asarray(b["query_start_loc"]), np.asarray(b["positions"])
        out = set()
        for i, rid in enumerate(np.asarray(b["req_ids"])[:n]):
            if int(pos[qsl[i + 1] - 1]) + 1 < len(self.jobs[int(rid) - 1].prompt):
                out.add(int(rid))
        return out

    # -- fan-out and fold, as serve_loop.cpp --
    @staticmethod
    def _ragged(out: dict):
        n = len(out["req_ids"])
        if "accepted_counts" not in out:
            return (np.ones(n, np.int32), np.arange(n + 1, dtype=np.int32),
                    np.asarray(out["tokens"], np.int32))
        return (np.asarray(out["accepted_counts"], np.int32).copy(),
                np.asarray(out["new_token_offsets"], np.int32),
                np.asarray(out["emitted_token_ids"], np.int32))

    def _fan_out(self, out: dict, no_emit: set):
        """Stream each live row's tokens (the length cut first, written back into the
        counts the fold reads) and return the fold's arrays."""
        acc, off, ids = self._ragged(out)
        rids = np.asarray(out["req_ids"]).astype(np.uint64)
        fin = np.asarray(out["finished"], dtype=bool).copy()
        keep = []
        for i, rid in enumerate(int(r) for r in rids):
            if rid in no_emit:
                continue
            keep.append(i)
            if rid not in self.live:
                continue
            s = self.streams[rid - 1]
            room = self.jobs[rid - 1].max_new - len(s)
            if room < acc[i]:
                acc[i] = max(room, 1)
            if acc[i] == 2:
                self.pairs.append((rid - 1, len(s)))
            s.extend(int(t) for t in ids[off[i]:off[i] + acc[i]])
            if fin[i] and len(s) < self.jobs[rid - 1].min_tokens:
                fin[i] = False     # the min_tokens floor (serve_loop.cpp fan_out_async)
        return rids, fin, acc, off, ids, keep

    def _retire(self, finished_ids) -> None:
        for rid in np.asarray(finished_ids).tolist():
            self.live.discard(int(rid))
            self.finished.append(int(rid))

    @staticmethod
    def _fold_args(fanned, all_rows: bool):
        """`step` / `step_end` arguments: every row (sync: the scheduler drops the
        intermediate chunk itself), or the kept rows (async: the collect leaves them
        out, serve_loop.cpp `compact_async_fold`)."""
        rids, fin, acc, off, ids, keep = fanned
        rows = np.arange(len(rids)) if all_rows else np.asarray(keep, dtype=np.int64)
        return (rids[rows].copy(), ids.copy(), fin[rows].copy(),
                {"accepted_counts": acc[rows].copy(),
                 "new_token_offsets": np.asarray(off, np.int32)[rows].copy()})

    # -- the two loops --
    def run(self, max_steps: int = 400) -> "ServedLoop":
        return self._run_async(max_steps) if self.async_loop else self._run_sync(max_steps)

    def _idle(self) -> bool:
        return self.e.num_running() + self.e.num_waiting() == 0

    def _run_sync(self, max_steps: int):
        b = self.e.step_initial()
        for _ in range(max_steps):
            if int(b["num_reqs"]) == 0:
                if self._idle():
                    return self
                b = self.e.step(np.zeros(0, np.uint64), np.zeros(0, np.int32),
                                np.zeros(0, bool))
                self._retire(b["finished_ids"])
                continue
            no_emit = self._no_emit(b)
            out = self.cb(self._fill(b), self.sp, None)
            rids, toks, fin, kw = self._fold_args(self._fan_out(out, no_emit), True)
            b = self.e.step(rids, toks, fin, **kw)
            self._retire(b["finished_ids"])
        raise AssertionError("the sync run did not drain")

    def _collect_fold(self, slot: int, no_emit: set) -> None:
        out = self.cb.collect(slot)
        rids, toks, fin, kw = self._fold_args(self._fan_out(out, no_emit), False)
        self._retire(self.e.step_end(rids, toks, fin, **kw)["finished_ids"])
        self._mark_surviving_cuts(slot, out)

    def _mark_surviving_cuts(self, slot: int, out: dict) -> None:
        """`ServeLoop::mark_surviving_cuts_` after the fold: of the rows the collect
        reported cut (``spec_cut_rows``), mark those whose request still runs. A
        request here only leaves by finishing (no abort, no preemption), so "still
        runs" is "not retired", and its spec slot is the one its row used."""
        rows = out.get("spec_cut_rows")
        if rows is None:
            return
        rids = np.asarray(out["req_ids"]).astype(np.uint64)
        keep = [int(r) for r in np.asarray(rows) if int(rids[int(r)]) in self.live]
        if keep:
            self.marked_rids.extend(int(rids[r]) for r in keep)
            self.cb.mark_cut(slot, np.asarray(keep, np.int32))

    def _run_async(self, max_steps: int):
        inflight, slot = None, 0
        for _ in range(max_steps):
            b = self.e.step_begin()
            launch = int(b["num_reqs"]) > 0
            no_emit = self._no_emit(b) if launch else set()
            if launch and int(b["num_prefills"]) > 0 and inflight is not None:
                self._collect_fold(*inflight)        # a prompt step is collected behind
                inflight = None
            if launch:
                self.launch_rows.append([int(r) for r in np.asarray(b["req_ids"])])
                self.cb.launch(self._fill(b), self.sp, slot)
            if inflight is not None:
                self._collect_fold(*inflight)
            inflight = (slot, no_emit) if launch else None
            slot ^= 1 if launch else 0
            if inflight is None and self._idle():
                return self
        raise AssertionError("the async run did not drain")
