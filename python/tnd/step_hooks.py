"""Points inside one step's launch where the serve loop may act -- model-agnostic.

EARLY COLLECT (`ServeLoop::collect_early`). The C++
serve loop launched a step with prompt rows only after it had collected the step in
flight, so the GPU idled from the end of that step until the host had launched the
prompt step's first kernels, and the prompt step began with no host lead (B300, q_nc
c128: a 16,384-token prompt step held the pipeline 333.3 ms p50 against 304.8 ms of
kernels). With early collect on, the loop launches the prompt step at once and the
launch collects the step in flight from inside: `ModelRunner.forward_launch` arms the
loop's callable here, a model that queues its prompt work layer by layer calls `fire()`
after a few layers (`early_collect_layer`), and the runner fires it after the forward
in any case (a graph replay, a model without the point). A model without the point
(`fires_early_collect` False) is collected just before its forward.

`fire()` calls the armed callable once; `disarm()` drops it. One step at a time: the
serve loop's driver thread is the only caller.

UNDER MTP ON THE ASYNC LOOP the fire may come after this launch has seeded a spec slot
that a finished request gave back (a prefill or chunk graph replay, the end-of-forward
fire, a one-token admitted row). That is safe: the collect it runs reports the EOS cut's
rows and marks no rollback itself; the C++ loop marks, after the fold, only the rows whose
request still runs on its slot (`serve._async_step_finisher`, `ServeLoop::mark_surviving_cuts_`).
"""
from __future__ import annotations

import os

__all__ = ["arm", "fire", "disarm", "armed", "early_collect_on", "early_collect_layer"]

_EARLY = None


def early_collect_on(env=None) -> bool:
    """``TND_EARLY_COLLECT``: ``1`` lets the serve loop collect the step in flight from
    inside a prompt step's launch, when that step in flight carries prompt rows itself
    (`ServeLoop::step_once_async`; a decode step in flight is collected first). Default
    off until the served matrix decides."""
    env = os.environ if env is None else env
    return str(env.get("TND_EARLY_COLLECT", "0")).strip() == "1"


def early_collect_layer(env=None) -> int:
    """The layer after which a layer loop fires the early collect
    (``TND_EARLY_COLLECT_LAYER``, default 4): the GPU work of layers 0..N is the
    prompt step's lead when the step in flight ends."""
    env = os.environ if env is None else env
    raw = str(env.get("TND_EARLY_COLLECT_LAYER", "")).strip()
    return int(raw) if raw else 4


def arm(fn) -> None:
    global _EARLY
    _EARLY = fn


def armed() -> bool:
    return _EARLY is not None


def fire() -> None:
    """Call the armed callable once (a no-op when nothing is armed)."""
    global _EARLY
    fn, _EARLY = _EARLY, None
    if fn is not None:
        fn()


def disarm() -> None:
    global _EARLY
    _EARLY = None
