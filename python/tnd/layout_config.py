"""Which serving layout this process belongs to, and the settings that follow from it.

A **layout** is how the GPUs of one launch serve one model (`csrc/serve_auto/launch.h`):

- ``single``: one process on one GPU.
- ``replicas``: N independent one-GPU copies behind `tnd-node-router`. Each copy is a
  ``single`` process on its own GPU; the router spreads the clients' sessions over them.
- ``ep``: expert-parallel ranks, one GPU each, that step in lockstep under the EP convoy.
- ``tp``: tensor-parallel ranks (rank 0 schedules, the others replay its steps).

Inside the process a replica copy and a one-GPU server look the same (an EP world of 1), so
`tnd-serve` tells every process it starts which layout it is in: ``TND_SERVE_LAYOUT``
(single | replicas | ep) and ``TND_SERVE_RANKS`` (the server processes behind its router that
share the clients' sessions). Without them (a rank started by hand) the layout is read from the
EP / TP world: a world above 1 is that layout, else ``single``.

Everything here is a pure function of (layout, GPU family, model, operator environment): no torch,
no CUDA, no I/O. Each decision returns its value and the reason that is logged with it
(`auto-config: <setting> = <value> (<reason>)`).
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Callable, Mapping, MutableMapping, Optional

logger = logging.getLogger(__name__)

LAYOUT_ENV = "TND_SERVE_LAYOUT"
RANKS_ENV = "TND_SERVE_RANKS"
GPU_FAMILY_ENV = "TND_SERVE_GPU_FAMILY"
LAYOUTS = ("single", "replicas", "ep", "tp")

#: The session router re-pins a conversation off its rank only when that rank holds more than
#: this many times the median rank's requests in flight (`NodeRouterPolicy`, watermark 2.0,
#: csrc/distributed/node_router.h). One rank of an EP group or one replica copy can therefore
#: hold up to twice its even share of the sessions. `tnd.serve._ROUTER_REPIN_WATERMARK` is the
#: same number. With seats on (`TND_ROUTER_SEATS=1`) the router places a new conversation by
#: the rank's free seats instead, so this watermark no longer bounds what a process holds:
#: `seat_budget` does.
ROUTER_REPIN_WATERMARK = 2.0


@dataclass(frozen=True)
class ServeLayout:
    """The layout this process serves in. ``ranks``: the server processes behind the router
    that share the clients' sessions (every EP rank of every group, or every copy); 1 for
    ``single``. ``reason``: where the layout was read from."""
    kind: str
    ranks: int
    reason: str

    @property
    def convoy(self) -> bool:
        """The EP convoy runs this process's steps in lockstep with its peers."""
        return self.kind == "ep"

    def describe(self) -> str:
        if self.kind == "single":
            return "single (one GPU)"
        unit = "copies" if self.kind == "replicas" else "ranks"
        return f"{self.kind} ({self.ranks} {unit} behind the router)"


def _int(raw, default: int = 0) -> int:
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return default


def serve_layout(args=None, env: Optional[Mapping[str, str]] = None) -> ServeLayout:
    """The layout of this process. ``args`` may carry ``expert_parallel_size`` /
    ``tensor_parallel_size``; ``env`` is ``os.environ`` by default.

    Order: an EP or TP world above 1 decides (a rank cannot be a replica copy); else
    ``TND_SERVE_LAYOUT`` from `tnd-serve`; else ``single``. ``TND_SERVE_RANKS`` gives the
    rank count; without it an EP rank counts its EP world."""
    env = os.environ if env is None else env
    ep = max(_int(getattr(args, "expert_parallel_size", 1), 1), _int(env.get("TND_EP_WORLD_SIZE"), 1))
    tp = max(_int(getattr(args, "tensor_parallel_size", 1), 1),
             _int(env.get("TND_TP_WORLD_SIZE") or env.get("WORLD_SIZE"), 1))
    named = str(env.get(LAYOUT_ENV, "") or "").strip().lower()
    ranks = _int(env.get(RANKS_ENV), 0)
    if ep > 1:
        n = ranks if ranks >= ep and named == "ep" else ep
        why = (f"{LAYOUT_ENV}=ep, {RANKS_ENV}={n} from tnd-serve" if named == "ep" and ranks >= ep
               else f"EP world {ep}")
        return ServeLayout("ep", n, why)
    if tp > 1:
        # One scheduler (rank 0) serves the whole TP group: the sessions are not split.
        return ServeLayout("tp", 1, f"TP world {tp}: rank 0 schedules for the group")
    if named == "replicas" and ranks > 1:
        return ServeLayout("replicas", ranks, f"{LAYOUT_ENV}=replicas, {RANKS_ENV}={ranks} from tnd-serve")
    if named == "ep":
        return ServeLayout("single", 1, f"{LAYOUT_ENV}=ep but the EP world is 1: one GPU")
    if named and named not in LAYOUTS:
        logger.warning("%s=%r is not one of %s; serving as one GPU", LAYOUT_ENV, named, LAYOUTS)
    return ServeLayout("single", 1, "no EP or TP world and no replicas launch")


def gpu_family(name: str) -> str:
    """``b300``, ``b200``, ``h200``, ``h100`` or ``other`` from a device name (the
    launcher's `NodeProbe::gpu_family` rule for the names it reads first)."""
    n = str(name or "").upper()
    for fam in ("B300", "B200", "H200", "H100"):
        if fam in n:
            return fam.lower()
    return "other" if n else ""


def seat_budget(sessions: int, seats: int, host_seats: int = 0) -> int:
    """``min(sessions, seats + host_seats)``: the conversations one process can hold when the
    router places by seats (`TND_ROUTER_SEATS=1`).

    ``seats``: the conversations this process's GPU KV pool holds (the engine reports it as
    ``/health``'s ``seats``); ``host_seats``: the ones the host tier's free slots hold. Both
    are counts, not bytes. With no number at all the budget is 0, which callers read as "no
    budget derived": they keep `rank_sessions`'s watermark rule rather than holding nothing.
    ``sessions`` 0 stays 0 (unknown)."""
    s = max(0, int(sessions or 0))
    return min(s, max(0, int(seats or 0)) + max(0, int(host_seats or 0)))


def rank_sessions(sessions: int, layout: ServeLayout, *, seats: int = 0,
                  host_seats: int = 0) -> tuple[int, str]:
    """``(sessions, why)``: how many of the clients' ``sessions`` one process can hold at once.

    ``--expected-sessions`` is the client concurrency of the whole launch. The router spreads
    it over ``layout.ranks`` processes, and its re-pin watermark lets one process hold up to
    `ROUTER_REPIN_WATERMARK` times its even share before a session moves. So one process holds
    ``min(S, ceil(watermark x ceil(S / ranks)))``; with one rank, all S. 0 stays 0 (unknown).

    With seats on the router places a new conversation by the rank's free seats, not by
    in-flight load, so the process holds `seat_budget` of them: ``min(S, seats +
    host_seats)``. ``seats`` 0 (no budget derived) keeps the watermark rule above.

    Before 2026-11-24 every EP rank and every replica copy sized its idle-conversation window
    planes for all S sessions (`tnd.serve._v4_plane_counts`), and a replica copy bounded its row
    ceiling by all S (`_session_rows_ceiling` got ranks = EP world = 1)."""
    s = max(0, int(sessions or 0))
    n = max(1, int(layout.ranks))
    seats, host_seats = max(0, int(seats or 0)), max(0, int(host_seats or 0))
    if s == 0:
        return 0, ""
    if seats > 0:
        held = seat_budget(s, seats, host_seats)
        where = "copy" if layout.kind == "replicas" else "process"
        return held, (f"{s} sessions, the router's seat budget: {seats} seats"
                      f"{f' + {host_seats} host seats' if host_seats else ''} hold {held} on "
                      f"this {where}")
    if n == 1:
        return s, f"{s} sessions, one process"
    even = -(-s // n)
    held = min(s, int(-(-(ROUTER_REPIN_WATERMARK * even) // 1)))
    return held, (f"{s} sessions over {n} {'copies' if layout.kind == 'replicas' else 'ranks'} = "
                  f"{even} each, x{ROUTER_REPIN_WATERMARK:g} for the router's re-pin watermark")


# --- per-layout environment settings ------------------------------------------------------------

@dataclass(frozen=True)
class EnvRule:
    """One row of `LAYOUT_ENV_RULES`. Empty ``layouts`` / ``gpus`` / ``models``: any.
    ``mtp``: None any, True only when the launch runs MTP speculation (``--mtp-speculative``),
    False only when it does not. ``pending``: the measurement that would change this row; empty
    when the row is measured or structural."""
    value: str
    reason: str
    layouts: tuple = ()
    gpus: tuple = ()
    models: tuple = ()
    pending: str = ""
    mtp: Optional[bool] = None

    def holds(self, layout: str, gpu: str, model: str, mtp: bool = False) -> bool:
        return ((not self.layouts or layout in self.layouts)
                and (not self.gpus or gpu in self.gpus)
                and (not self.models or model in self.models)
                and (self.mtp is None or self.mtp == bool(mtp)))


_REPLICAS_GAP = "the 2026-11-24 V4 replicas-gap study"
_PIN_PLAN = "the 2026-11-24 host-tier pin-before-ready study"

#: Engine switches whose best value may differ by layout, GPU family and model. The first row
#: that holds decides. To flip a setting for one layout once its measurement lands, add (or edit)
#: one row above the catch-all and drop its ``pending`` text. Every value here equals the code
#: default on 2026-11-24 except ``TND_RUNNER_PACKED_INPUTS`` under ``ep`` (2026-11-25, flipped
#: for the B300 arm of the 2026-11-25 EP decode-step study, its ``pending`` names the A/B); the
#: table puts the choice point in one place and logs why each value stands.
LAYOUT_ENV_RULES: dict[str, tuple[EnvRule, ...]] = {
    # `tnd.step_hooks.early_collect_on`; the C++ gate is `ServeLoop::step_once_async`.
    "TND_EARLY_COLLECT": (
        EnvRule("0", "the EP convoy never collects early (serve_loop.cpp step_once_async: "
                     "convoy_ == nullptr), so the switch has no effect here",
                layouts=("ep", "tp")),
        EnvRule("1", "measured on 4x B300 replicas (arm tnd_rep4_fix_ec against tnd_rep4_fix, "
                     "2026-11-24): out tok/s equal or higher on all 5 shared cells (q_nc4 c512 "
                     "+15.1 %, j120 +1.0 %, the rest within -0.3 %), ITL p50 equal or lower "
                     "(q_nc4 c512 55.6 vs 64.9 ms), all 7 cells clean. Those arms ran without "
                     "MTP; the row holds with --mtp-speculative too (engineer's decision, "
                     "2026-11-26): the two run together correctly in code (CPU tests, "
                     "ServeLoopAsyncA6Slot), UNMEASURED on a GPU as a pair",
                layouts=("replicas",), gpus=("b300",),
                pending="with MTP: 4x B300 replicas, --mtp-speculative, TND_EARLY_COLLECT=1 "
                        "against =0, EOS honoured, replies compared "
                        "(MTP default-on without EP, 2026-11-26)"),
        EnvRule("0", "off until measured on a replicas node of this GPU",
                layouts=("replicas",),
                pending=f"4x B300 arm tnd_rep4_fix_ec against tnd_rep4_fix ({_REPLICAS_GAP}): "
                        f"flip when it wins q_nc4/q_mt4/j120 with ITL p50 within 2 %"),
        EnvRule("0", "off until measured on one GPU; the earlier form, which also collected "
                     "behind decode steps, lost 12.2 % at c32 on 1x B200",
                layouts=("single",),
                pending=f"1x B200 arms rg_fixec1/rg_fixec2 against rg_fix1/rg_fix2 ({_REPLICAS_GAP})"),
    ),
    # `tnd.kv_host_tier.default_pin_policy`.
    "TND_KV_HOST_PIN_POLICY": (
        EnvRule("start", "lazy pinning held every rank of the convoy: 4x B300 EP4 decode step "
                         f"15.8 ms while pinning, 11.6 ms after; lg4 c128 -7.2 % ({_PIN_PLAN})",
                layouts=("ep",),
                pending="the start-up cost of pinning before ready (arm I on 4x B300 EP4: "
                        "the `pinned X GiB before ready in W s` line)"),
        EnvRule("start", "lazy pinning logged prompt-step host prep p90/p99 208/369 ms on 4x B300 "
                         f"replicas ({_PIN_PLAN}); a registration holds the CUDA driver of the copy",
                layouts=("replicas", "single"),
                pending="the start-up cost per copy, estimated 17-410 s (arm I; "
                        f"{_PIN_PLAN} step 2)"),
        EnvRule("start", "the tier is not served under tensor parallelism", layouts=("tp",)),
    ),
    # F3.2's KV admission cluster under EP: present and off (each read by the "KV admission"
    # block of `ServeLoop`, csrc/server/serve_loop.cpp); F8.3's `tnd_ep_kvadm` arm flips them on.
    "TND_LPM_SCHEDULING": (
        EnvRule("0", "UNMEASURED under a convoy: a rank's cache-hit reorder changes the rows it "
                     "launches, and every rank waits for the group's slowest round",
                layouts=("ep",),
                pending="F8.3: 8x B200 EP4 (tnd_ep_kvadm against tnd_ep4) and 4x B200, "
                        "TND_LPM_SCHEDULING=1 against =0, out tok/s and ITL p50"),
    ),
    "TND_KV_FIT_CAP": (
        EnvRule("1", "F8.3 treatment arm on B300 EP (branch claude/ep-kv-fit-cap-b300, not "
                     "merged until measured): 2x B300 EP2, DeepSeek-V4-Flash, agent-sessions-c512-b300 (runs 20261128185931 and 20261128221602, 2026-11-28): c256 hit 96.7 % of 439.8M input tokens, 14.70M TPM/GPU; c512 hit 0.0 % of 59.45M, 1.99M TPM/GPU, TTFT p50 1,243-1,273 s. 512 sessions x ~205k tokens (~105M) exceed the 30.8M-token GPU pool of 2 ranks (15.38M each) plus their 58.9M-token host tier (an LRU that restored 0 of 1.2M spilled blocks), so with the cap off every prefix is evicted before its session returns",
                layouts=("ep",), gpus=("b300",),
                pending="F8.3 on 2x B300 EP2: this DEB against DEB 46192869841 at c256 and c512, "
                        "TPM, cache hit, out tok/s and ITL p50; keep only if c512 rises and c256 "
                        "holds within 2 %"),
        EnvRule("0", "UNMEASURED under a convoy: a refused head idles the group's next round "
                     "unless every rank refuses it in the same round (F3.4)",
                layouts=("ep",),
                pending="F8.3: 8x B200 EP4 and 4x B200, TND_KV_FIT_CAP=1 against =0, out tok/s "
                        "and ITL p50"),
    ),
    "TND_KV_FIT_CAP_LINGER": (
        EnvRule("0", "changes nothing while the cap is off; with the cap on no EP arm has "
                     "measured the steps a finished request's blocks stay counted",
                layouts=("ep",),
                pending="F8.3: with TND_KV_FIT_CAP=1, linger 1 against 0 on 8x B200 EP4 and "
                        "4x B200"),
    ),
    "TND_KV_STAY_SET": (
        EnvRule("1", "follows the fit cap on the F8.3 B300 EP treatment arm: the pins keep a "
                     "returning session's prefix resident while the cap queues the sessions that "
                     "do not fit (same evidence as TND_KV_FIT_CAP's B300 EP row)",
                layouts=("ep",), gpus=("b300",),
                pending="F8.3 on 2x B300 EP2, together with TND_KV_FIT_CAP=1 (same A/B)"),
        EnvRule("0", "follows the fit cap, and the pins are UNMEASURED under a convoy: a miss "
                     "is admitted only into blocks no member holds, so a refusal must be held "
                     "by every rank at once (F3.4)",
                layouts=("ep",),
                pending="F8.3: 8x B200 EP4 and 4x B200, TND_KV_STAY_SET=1 against =0 with the "
                        "cap on, out tok/s and ITL p50"),
    ),
    "TND_LPM_HOLD": (
        EnvRule("0", "needs LPM, which is off under EP on these rows; a hit head is its own "
                     "request and an unhit one cannot be held (F3.4), so the hold changes "
                     "nothing here",
                layouts=("ep",),
                pending="F8.3: 8x B200 EP4 and 4x B200, TND_LPM_HOLD=1 against =0 with "
                        "TND_LPM_SCHEDULING=1"),
    ),
    # `ServeLoop` reads it after the convoy attaches; the C++ gate is
    # `SchedulerCore::fair_active_` and the input `SchedulerCore::note_group_step_ns`.
    "TND_KV_FAIR_ADMISSION_EP": (
        EnvRule("0", "the ranks of a convoy step together, so one rank's deadline rule moves every "
                     "rank at once and the local clock gap prices only that rank's compute; the "
                     "group's round period feeds the rule instead, and no cell has measured it",
                layouts=("ep",),
                pending="4x B300 EP4 and 8x B200 EP8: TND_KV_FAIR_ADMISSION_EP=1 against =0 at "
                        "c256 and c512, out tok/s and ITL p50 (F8.3)"),
        EnvRule("0", "off a convoy the switch is logged as IGNORED and fair admission keeps this "
                     "process's own step time",
                pending="no arm is queued; a convoy of one rank keeps the local step time"),
    ),
    # `tnd.model_runner.packed_inputs_on`, read per step.
    "TND_RUNNER_PACKED_INPUTS": (
        EnvRule("1", "the eager step's int inputs ride one pinned copy: on 4x B300 EP4 "
                     "(DeepSeek-V4-Flash, lg4 c128, nsys 2026-11-24) 19 of the 36 device ops a "
                     "decode step ran outside its graph were these inputs (7 int32 copies, 7 "
                     "widening kernels, the in-flight rows' 2 copies and gather/scatter, the "
                     "narrow table's copy); packed they are 4 (EP decode-step study, 2026-11-25)",
                layouts=("ep",),
                pending="4x B300 EP4 arm against TND_RUNNER_PACKED_INPUTS=0 "
                        "(EP decode-step study, 2026-11-25)"),
        EnvRule("0", "measured neutral on 1x B200: every cell within 0.7 % of the unpacked "
                     "inputs (V4 decode ITL study, 2026-11-23)",
                pending="no replicas or TP arm has run it"),
    ),
    # `tnd.model_runner._RELEASE_REUSE_CACHE`, read when the module is imported.
    "TND_RELEASE_REUSE_CACHE": (
        EnvRule("1", "keeps the allocator cache before a prompt step it already holds: every "
                     "prompt step released and re-allocated 7-12 segments (1x B200 trace, "
                     f"100 % of q_nc prompt steps; {_REPLICAS_GAP} change 2)",
                layouts=("replicas", "single"),
                pending=f"4x B300 arm tnd_rep4_fix_rel0 ({_REPLICAS_GAP}) and the 1x B200 rg arms"),
        EnvRule("1", "the same rule as one GPU; no EP arm has run it",
                pending="no EP arm is queued"),
    ),
    # `tnd.models.deepseek_v4_attention.defer_refusals`.
    "TND_V4_DEFER_REFUSALS": (
        EnvRule("1", "the key-coverage refusals are read at the step's collect, not by a host "
                     f"read inside the prompt launch ({_REPLICAS_GAP} change 3)",
                pending="every layout: the B300 rep4 and B200 rg traces show whether the "
                        "device sync before the early-collect point is gone"),
    ),
    # `tnd.model_runner` kernel variant warm.
    "TND_KERNEL_VARIANT_WARM": (
        EnvRule("1", "a kernel variant compiled inside a served step stalls that step, and under "
                     "the EP convoy every rank waits for it (463f56a02, served-step compile "
                     "residue); =0 is an A/B switch only"),
    ),
    # `csrc/server/autotune.cpp:parse_autotune_mode`.
    "TND_AUTOTUNE": (
        EnvRule("off", "opt-in until a served A/B shows it helps (self-tuning design, 2026-11-07); simulate "
                       "logs proposals and changes nothing",
                pending="no served A/B of simulate or apply on any layout"),
    ),
}


@dataclass(frozen=True)
class LayoutEnvDecision:
    name: str
    value: str
    reason: str
    operator: bool      # the operator's environment set it; the table did not


def layout_env_decisions(layout: ServeLayout, env: Optional[Mapping[str, str]] = None, *,
                         gpu: str = "", model: str = "", mtp: bool = False,
                         rules: Optional[Mapping[str, tuple]] = None) -> list[LayoutEnvDecision]:
    """One decision per setting of ``rules`` (default `LAYOUT_ENV_RULES`): the operator's value
    when ``env`` sets it, else the first row that holds for (layout, gpu, model, mtp). ``mtp``:
    the launch runs MTP speculation (``--mtp-speculative``). Pure."""
    env = os.environ if env is None else env
    rules = LAYOUT_ENV_RULES if rules is None else rules
    out = []
    for name, rows in rules.items():
        raw = env.get(name)
        if raw is not None and str(raw).strip() != "":
            out.append(LayoutEnvDecision(name, str(raw).strip(), "operator-set; the layout table "
                                         "is not applied", True))
            continue
        row = next((r for r in rows if r.holds(layout.kind, gpu, model, mtp)), None)
        if row is None:
            continue
        why = row.reason + (f"; pending measurement: {row.pending}" if row.pending else "")
        out.append(LayoutEnvDecision(name, row.value, why, False))
    return out


def apply_layout_env(layout: ServeLayout, env: Optional[MutableMapping[str, str]] = None, *,
                     gpu: str = "", model: str = "", mtp: bool = False,
                     log: Optional[Callable[[str], None]] = None) -> list[LayoutEnvDecision]:
    """Write each table decision to ``env`` (the operator's values are left as they are) and
    log one ``auto-config: NAME = value (reason)`` line per setting. Call before anything reads
    these variables: `tnd.model_runner` reads ``TND_RELEASE_REUSE_CACHE`` at import."""
    env = os.environ if env is None else env
    log = logger.info if log is None else log
    decisions = layout_env_decisions(layout, env, gpu=gpu, model=model, mtp=mtp)
    for d in decisions:
        if not d.operator:
            env[d.name] = d.value
        log(f"auto-config: {d.name} = {d.value} ({d.reason}; layout {layout.kind}"
            f"{', ' + gpu if gpu else ''}{', ' + model if model else ''}"
            f"{', MTP' if mtp else ''})")
    return decisions
