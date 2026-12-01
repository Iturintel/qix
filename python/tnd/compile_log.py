"""tnd.compile_log -- one log line for every JIT compile that happens inside a served step.

Autobench run 20261123123343 (4x B300, DeepSeek-V4-Flash, EP4) served 0 requests. Rank 1
compiled three `_compressor_feed_kernel` variants for 51 s inside its first served prompt
chunk, and logged nothing for 84 s; the cause was found from the times of the Triton cache
files. This module makes such a compile visible the moment it ends.

What it hooks (`install`, idempotent, safe to call again once more libraries are loaded):

- Triton: ``triton.knobs.runtime.jit_cache_hook`` (called before a compile) and
  ``jit_post_compile_hook`` (after it), Triton >= 3.4; ``JITFunction.cache_hook`` /
  ``compiled_hook`` before that. A hook already installed is chained. The pre-compile hook
  never returns a true value: Triton would then skip the compile.

  Triton calls the post-compile hook only when the compile returns (3.4 ``JITFunction.run``,
  3.6 ``JITFunction._do_compile``; neither has a ``try/finally``). A compile that raises (the
  autotuner drops a config on ``CompileTimeAssertionFailure`` or ``PTXASError`` and goes on)
  never reaches it. Three things close such a compile, so every `begin` has its `end`:
  the pre-compile hook wraps the kernel's own ``compile`` and ``ASTSource`` (attributes Triton
  sets on each ``JITFunction``), and an exception there closes the compile, marked failed; a
  pre-compile hook that finds a compile still open on its thread closes it first (compiles
  never nest on one thread); and under Triton 3.6's ``AsyncCompileMode`` (the compile runs
  on a pool thread) no record opens at all, so that compile counts as busy time.
- FlashInfer: ``flashinfer.jit.core.JitSpec.build``, when FlashInfer is loaded.
- DeepGEMM: ``deep_gemm.jit.compiler.build`` where DeepGEMM compiles from Python (1.x).
  DeepGEMM 2.x compiles in C++, inside the call that first needs a kernel, and offers no
  hook. Under expert parallelism (``TND_EP_WORLD_SIZE`` > 1) every DeepGEMM 2.x call whose
  name holds one of `DEEP_GEMM_CALL_WORDS` is bracketed on the C++ compile clock instead, so
  a rank inside such a call counts as compiling, and so as making progress. A call that
  holds the host `DEEP_GEMM_LONG_CALL_S` or longer after ready prints a line. Outside EP no
  convoy reads the clock, and the bracket would only add Python time to every call.

Before `mark_ready` (the server's ``TND server listening`` line) a compile is only counted.
After it, each compile prints one line::

    [TND-COMPILE] rank 1 step 5066: Triton _compressor_feed_kernel compiled in 17.21 s
    inside a served step (base_m: i64, ...; constexpr RATIO=4, ...)

`summary_line` is the exit line. `set_native` connects the C++ compile clock
(``_tnd_server.compile_begin`` / ``compile_end``): a rank's convoy heartbeat then reports the
time it spent compiling, and rank 0 counts a compile in flight as progress
(``tnd::convoy_progress``, csrc/distributed/convoy_coordinator.h).

A compile on one rank stalls every rank of an EP group: each forward exchanges with every
peer at each MoE layer. Autobench run 20261124082801: ranks 0, 2 and 3 compiled three
`_compressor_feed_kernel` variants (21.3-21.5 s) in step 3193; rank 1 compiled nothing
(its three compiles there were disk-cache hits, 0.00 s each, all bracketed) and waited
21.9 s in the exchange. Its own clock rightly read 4 ms. Rank 0's coordinator now counts the
progress of every rank the round waits for, so the peers' compiles count for rank 1 too.

Host-only and torch-free: the tests drive it with Triton's own hook call when Triton is
importable, and with the same keyword arguments otherwise.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from typing import Callable, NamedTuple, Optional

logger = logging.getLogger(__name__)

TAG = "[TND-COMPILE]"

#: DeepGEMM 2.x calls bracketed on the compile clock under EP: the names that hold one of
#: these words (its GEMMs, einsums, MQA logits and metadata, MegaMoE, attention).
DEEP_GEMM_CALL_WORDS = ("gemm", "einsum", "mqa", "logits", "mega_moe", "attention")
#: A bracketed DeepGEMM call that holds the host this long after ready prints a line. A call
#: that finds its kernel cached returns in microseconds; a JIT compile takes seconds.
DEEP_GEMM_LONG_CALL_S = 1.0


class CompileRecord(NamedTuple):
    """One compile: what, how long, where."""
    kind: str          # "Triton", "FlashInfer", "DeepGEMM"
    name: str          # kernel or op name
    signature: str     # the compile key, as far as the library tells it
    seconds: float
    rank: int
    step: int          # the served step it happened in (-1: none known)
    after_ready: bool
    failed: str = ""   # why the compile did not finish ("": it did)


class _Open:
    """One compile in flight: what `begin` returns. `end` closes it once; a second `end` of
    the same compile does nothing, so the C++ clock never loses another compile's begin."""
    __slots__ = ("kind", "name", "signature", "t0", "closed")

    def __init__(self, kind: str, name: str, signature: str, t0: float):
        self.kind, self.name, self.signature, self.t0 = kind, name, signature, t0
        self.closed = False


def _env_rank() -> int:
    for name in ("TND_EP_RANK", "TND_TP_RANK", "RANK"):
        raw = os.environ.get(name, "")
        if raw.strip().lstrip("-").isdigit():
            return int(raw)
    return 0


class CompileLog:
    """The process's compile log. Thread-safe: compiles may run on the serve loop's driver
    thread and on the load-time warm thread."""

    def __init__(self, rank: Optional[int] = None, out=None):
        self._lock = threading.Lock()
        self._local = threading.local()
        self.rank = _env_rank() if rank is None else int(rank)
        self.ready = False
        self.before: list = []          # records before ready
        self.after: list = []           # records after ready
        self._out = out                 # a stream for the lines; None: stderr
        self._native_begin: Optional[Callable[[], None]] = None
        self._native_end: Optional[Callable[[], None]] = None
        self._native_step: Optional[Callable[[], int]] = None
        self._installed: dict = {}      # hook name -> description
        self._missing: dict = {}        # library -> why there is no hook
        # Triton 3.6: returns the active AsyncCompileMode (None: compiles run inline).
        self._triton_async: Optional[Callable[[], object]] = None

    # ---- wiring ---------------------------------------------------------------------------

    def set_native(self, begin=None, end=None, step=None) -> None:
        """The C++ compile clock and the served step (``_tnd_server.compile_begin``,
        ``compile_end``, ``served_step``). Any may be None."""
        self._native_begin, self._native_end, self._native_step = begin, end, step

    def mark_ready(self) -> None:
        """From here on every compile prints its line: the server is serving."""
        with self._lock:
            self.ready = True

    def hooks(self) -> str:
        """One start-up line: which libraries are hooked, and why the others are not."""
        on = ", ".join(f"{k} ({v})" for k, v in sorted(self._installed.items())) or "none"
        off = "; ".join(f"{k}: {v}" for k, v in sorted(self._missing.items()))
        return f"compile log: hooks on {on}" + (f"; no hook for {off}" if off else "")

    # ---- the record ------------------------------------------------------------------------

    def begin(self, kind: str, name: str, signature: str = "") -> _Open:
        """Start one compile. Returns a token for `end`."""
        if self._native_begin is not None:
            try:
                self._native_begin()
            except Exception:  # noqa: BLE001 -- the log must never stop a compile
                pass
        return _Open(kind, name, signature, time.perf_counter())

    def end(self, token: _Open, failed: str = "") -> Optional[CompileRecord]:
        """End the compile `token` started; log it when the server is ready. `failed` says
        why the compile did not finish. A token already ended returns None and changes
        nothing."""
        with self._lock:
            if token.closed:
                return None
            token.closed = True
        seconds = time.perf_counter() - token.t0
        if self._native_end is not None:
            try:
                self._native_end()
            except Exception:  # noqa: BLE001
                pass
        return self._record(token.kind, token.name, token.signature, seconds, failed)

    def _record(self, kind: str, name: str, signature: str, seconds: float,
                failed: str = "") -> CompileRecord:
        """Keep one record; print its line when the server is ready."""
        step = -1
        if self._native_step is not None:
            try:
                step = int(self._native_step())
            except Exception:  # noqa: BLE001
                step = -1
        with self._lock:
            rec = CompileRecord(kind, name, signature, seconds, self.rank, step, self.ready,
                                failed)
            (self.after if self.ready else self.before).append(rec)
        if rec.after_ready:
            self._print(self.line(rec))
        return rec

    @staticmethod
    def line(rec: CompileRecord) -> str:
        sig = f" ({rec.signature})" if rec.signature else ""
        if rec.kind == "DeepGEMM call":
            return (f"{TAG} rank {rec.rank} step {rec.step}: DeepGEMM {rec.name} held the host "
                    f"{rec.seconds:.2f} s inside a served step (DeepGEMM 2.x compiles inside "
                    f"its calls; no hook names the kernel)")
        if rec.failed:
            return (f"{TAG} rank {rec.rank} step {rec.step}: {rec.kind} {rec.name} compile "
                    f"FAILED after {rec.seconds:.2f} s inside a served step ({rec.failed}){sig}")
        return (f"{TAG} rank {rec.rank} step {rec.step}: {rec.kind} {rec.name} compiled in "
                f"{rec.seconds:.2f} s inside a served step{sig}")

    def summary_line(self) -> str:
        """The exit line: compiles after ready (count, seconds, the longest), and before."""
        with self._lock:
            after, before = list(self.after), list(self.before)
        tot_a = sum(r.seconds for r in after)
        tot_b = sum(r.seconds for r in before)
        longest = max(after, key=lambda r: r.seconds) if after else None
        tail = (f", longest {longest.seconds:.2f} s: {longest.kind} {longest.name} at step "
                f"{longest.step}" if longest is not None else "")
        n_failed = sum(1 for r in after + before if r.failed)
        return (f"{TAG} rank {self.rank}: {len(after)} compile(s) inside served steps "
                f"({tot_a:.2f} s{tail}); {len(before)} before ready ({tot_b:.2f} s)"
                + (f"; {n_failed} of them failed" if n_failed else ""))

    def _print(self, text: str) -> None:
        out = self._out if self._out is not None else sys.stderr
        try:
            print(text, file=out, flush=True)
        except Exception:  # noqa: BLE001
            pass

    # ---- Triton -----------------------------------------------------------------------------

    def triton_pre_hook(self, prev=None):
        """Triton's pre-compile hook: start a record, after `prev` (a hook already there)."""
        def hook(*, key=None, repr=None, fn=None, compile=None, is_manual_warmup=False,
                 already_compiled=False, **kw):
            if prev is not None:
                got = prev(key=key, repr=repr, fn=fn, compile=compile,
                           is_manual_warmup=is_manual_warmup,
                           already_compiled=already_compiled, **kw)
                if got:
                    return got  # the earlier hook asked Triton to skip: no compile follows
            if already_compiled:
                return None
            if self._async_compile_active():
                # Triton 3.6 AsyncCompileMode: the compile runs on a pool thread and its
                # post-compile hook runs only if it succeeds. Nothing here could close a
                # failed one, so none opens: this compile counts as busy time.
                return None
            stack = self._stack()
            # Compiles never nest on one thread (a Triton compile launches no kernel), so a
            # compile still open here raised somewhere the guards below do not reach.
            while stack:
                _, _, stale = stack.pop()
                self.end(stale, failed="its compile raised before Triton's post-compile hook")
            # Triton names the kernel by its __qualname__; the last part is the kernel.
            name = str(getattr(fn, "name", None) or "?").rsplit(".", 1)[-1]
            jf = getattr(fn, "jit_function", None)
            stack.append((str(key), id(jf), self.begin("Triton", name,
                                                       triton_signature(fn, compile or {}))))
            if jf is not None:
                # Triton calls these two between this hook and the post-compile hook.
                self._guard(jf, "ASTSource")
                self._guard(jf, "compile")
            return None
        return hook

    def triton_post_hook(self, prev=None):
        """Triton's post-compile hook: end the record `triton_pre_hook` started."""
        def hook(*, key=None, repr=None, fn=None, compile=None, is_manual_warmup=False,
                 already_compiled=False, **kw):
            stack = self._stack()
            for i in range(len(stack) - 1, -1, -1):
                if stack[i][0] == str(key):
                    _, _, token = stack.pop(i)
                    self.end(token)
                    break
            if prev is not None:
                return prev(key=key, repr=repr, fn=fn, compile=compile,
                            is_manual_warmup=is_manual_warmup,
                            already_compiled=already_compiled, **kw)
            return None
        return hook

    def _stack(self) -> list:
        """This thread's open Triton compiles: (key, id of the JITFunction, token)."""
        st = getattr(self._local, "stack", None)
        if st is None:
            st = self._local.stack = []
        return st

    def _async_compile_active(self) -> bool:
        probe = self._triton_async
        if probe is None:
            return False
        try:
            return probe() is not None
        except Exception:  # noqa: BLE001
            return False

    def _guard(self, jf, attr: str) -> None:
        """Wrap ``jf.<attr>`` so an exception from it closes this thread's open compile of
        `jf`, marked failed, then re-raises. Triton sets ``compile`` and ``ASTSource`` on
        each JITFunction when it builds the device's binder, and sets them again for a new
        device, so the pre-compile hook calls this before every compile. A launch from the
        kernel cache never reaches it."""
        orig = getattr(jf, attr, None)
        if orig is None or getattr(orig, "_tnd_compile_guard", None) is self:
            return
        log = self

        def guarded(*a, **k):
            try:
                return orig(*a, **k)
            except BaseException as e:
                # One line: a ptxas error carries the assembler's whole output.
                log._close_failed(jf, f"{type(e).__name__}: {' '.join(str(e).split())}"[:200])
                raise
        guarded._tnd_compile_guard = self
        guarded.__wrapped__ = orig
        try:
            setattr(jf, attr, guarded)
        except Exception:  # noqa: BLE001 -- a read-only attribute: the stale-close covers it
            pass

    def _close_failed(self, jf, why: str) -> None:
        """Close the newest open compile of `jf` on this thread, marked failed."""
        stack = self._stack()
        for i in range(len(stack) - 1, -1, -1):
            if stack[i][1] == id(jf):
                _, _, token = stack.pop(i)
                self.end(token, failed=why)
                return

    # ---- install ----------------------------------------------------------------------------

    def install(self, triton_runtime=None) -> str:
        """Hook every library this process has loaded; returns `hooks()`. ``triton_runtime``:
        an object with ``jit_cache_hook`` / ``jit_post_compile_hook`` (tests); default
        ``triton.knobs.runtime``, or ``JITFunction`` on an older Triton."""
        self._install_triton(triton_runtime)
        self._install_flashinfer()
        self._install_deep_gemm()
        return self.hooks()

    def _install_triton(self, rt=None) -> None:
        # The key is "Triton", as stored below. serve.py installs twice (before model load,
        # then after it, for FlashInfer / DeepGEMM loaded later); a second Triton hook in
        # the chain would close the first hook's open record as a failed compile.
        if "Triton" in self._installed:
            return
        pre_attr, post_attr, where = "jit_cache_hook", "jit_post_compile_hook", "knobs"
        if rt is None:
            try:
                import triton  # noqa: F401
            except Exception as e:  # noqa: BLE001
                self._missing["Triton"] = f"not importable ({type(e).__name__})"
                return
            knobs = getattr(__import__("triton"), "knobs", None)
            rt = getattr(knobs, "runtime", None) if knobs is not None else None
            if rt is None or not hasattr(rt, pre_attr):
                from triton.runtime.jit import JITFunction
                rt, pre_attr, post_attr, where = JITFunction, "cache_hook", "compiled_hook", \
                    "JITFunction"
        if not hasattr(rt, pre_attr):
            self._missing["Triton"] = "no JIT cache hook in this version"
            return
        if self._triton_async is None:
            try:  # in Triton 3.6, not in 3.4
                from triton.runtime import _async_compile
                self._triton_async = _async_compile.active_mode.get
            except Exception:  # noqa: BLE001
                pass
        prev_pre = getattr(rt, pre_attr, None)
        prev_post = getattr(rt, post_attr, None) if hasattr(rt, post_attr) else None
        setattr(rt, pre_attr, self.triton_pre_hook(prev_pre))
        if hasattr(rt, post_attr) or where == "knobs":
            setattr(rt, post_attr, self.triton_post_hook(prev_post))
        else:
            self._missing["Triton"] = "a pre-compile hook only: seconds are not measured"
        self._installed["Triton"] = where

    def _install_flashinfer(self) -> None:
        if "FlashInfer" in self._installed:
            return
        if "flashinfer" not in sys.modules:
            self._missing.setdefault("FlashInfer", "not loaded")
            return
        try:
            from flashinfer.jit import core as fi_core
            spec = getattr(fi_core, "JitSpec")
        except Exception as e:  # noqa: BLE001
            self._missing["FlashInfer"] = f"no JitSpec ({type(e).__name__})"
            return
        if not callable(getattr(spec, "build", None)):
            self._missing["FlashInfer"] = "JitSpec has no build()"
            return
        _wrap_method(spec, "build", self, "FlashInfer",
                     lambda obj: str(getattr(obj, "name", "?")))
        self._missing.pop("FlashInfer", None)
        self._installed["FlashInfer"] = "JitSpec.build"

    def _install_deep_gemm(self) -> None:
        if "DeepGEMM" in self._installed:
            return
        if "deep_gemm" not in sys.modules:
            self._missing.setdefault("DeepGEMM", "not loaded")
            return
        try:
            from deep_gemm.jit import compiler as dg_compiler  # DeepGEMM 1.x
        except Exception:  # noqa: BLE001
            why = "its JIT compiles in C++ (DeepGEMM 2.x): no Python hook"
            if _ep_world() <= 1:
                self._missing["DeepGEMM"] = why + "; its calls are bracketed only under EP"
                return
            n = self._bracket_deep_gemm_calls(sys.modules["deep_gemm"])
            if not n:
                self._missing["DeepGEMM"] = why + "; no call to bracket"
                return
            self._missing.pop("DeepGEMM", None)
            self._installed["DeepGEMM"] = (f"{n} calls bracketed on the compile clock: 2.x "
                                           "compiles inside them, in C++")
            return
        if not callable(getattr(dg_compiler, "build", None)):
            self._missing["DeepGEMM"] = "deep_gemm.jit.compiler has no build()"
            return
        orig = dg_compiler.build

        def build(name, *a, **k):
            token = self.begin("DeepGEMM", str(name))
            try:
                return orig(name, *a, **k)
            finally:
                self.end(token)
        dg_compiler.build = build
        self._missing.pop("DeepGEMM", None)
        self._installed["DeepGEMM"] = "jit.compiler.build"


    def _bracket_deep_gemm_calls(self, mod) -> int:
        """Bracket every DeepGEMM 2.x call named by `DEEP_GEMM_CALL_WORDS` (`_bracket`).
        Returns how many calls are bracketed. TND calls them as ``deep_gemm.<name>(...)``,
        looked up at each call, so replacing the module attribute reaches every caller."""
        n = 0
        for name in sorted(dir(mod)):
            if name.startswith("_") or not any(w in name for w in DEEP_GEMM_CALL_WORDS):
                continue
            fn = getattr(mod, name, None)
            if fn is None or isinstance(fn, type) or not callable(fn):
                continue
            if getattr(fn, "_tnd_compile_bracket", None) is not self:
                try:
                    setattr(mod, name, self._bracket(name, fn))
                except Exception:  # noqa: BLE001 -- a read-only attribute stays unbracketed
                    continue
            n += 1
        return n

    def _bracket(self, name: str, fn):
        """``fn`` with its host time on the C++ compile clock. A call of
        `DEEP_GEMM_LONG_CALL_S` or longer is recorded (kind ``"DeepGEMM call"``)."""
        log = self

        def call(*a, **k):
            begin = log._native_begin
            if begin is not None:
                try:
                    begin()
                except Exception:  # noqa: BLE001 -- the log must never stop a call
                    pass
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - t0
                end = log._native_end
                if end is not None:
                    try:
                        end()
                    except Exception:  # noqa: BLE001
                        pass
                if dt >= DEEP_GEMM_LONG_CALL_S:
                    log._record("DeepGEMM call", name, "", dt)
        call._tnd_compile_bracket = self
        call.__wrapped__ = fn
        call.__name__ = call.__qualname__ = name
        call.__doc__ = getattr(fn, "__doc__", None)
        return call


def _ep_world() -> int:
    """``TND_EP_WORLD_SIZE`` as the launcher sets it (1 when unset or unreadable)."""
    raw = os.environ.get("TND_EP_WORLD_SIZE", "").strip()
    return int(raw) if raw.isdigit() else 1


def _wrap_method(cls, attr: str, log: CompileLog, kind: str, name_of) -> None:
    orig = getattr(cls, attr)

    def wrapped(self, *a, **k):
        token = log.begin(kind, name_of(self))
        try:
            return orig(self, *a, **k)
        finally:
            log.end(token)
    wrapped.__wrapped__ = orig
    setattr(cls, attr, wrapped)


def _param_names(fn) -> list:
    jf = getattr(fn, "jit_function", None) or fn
    params = getattr(jf, "params", None)
    if params:
        return [getattr(p, "name", str(i)) for i, p in enumerate(params)]
    return list(getattr(jf, "arg_names", []) or [])


def triton_signature(fn, compile: dict) -> str:
    """The compile key as a short string: the typed arguments, the constexprs, and the
    arguments Triton specialized as divisible by 16. Never raises."""
    try:
        names = _param_names(fn)
        sig = compile.get("signature") or {}
        typed = [f"{k}: {v}" for k, v in sig.items() if v != "constexpr"]

        def pname(path) -> str:
            path = tuple(path) if isinstance(path, (tuple, list)) else (path,)
            if path and isinstance(path[0], int) and path[0] < len(names):
                return names[path[0]] + "".join(f"[{i}]" for i in path[1:])
            return str(path[0] if len(path) == 1 else path)
        consts = compile.get("constants") or {}
        cx = [f"{pname(p)}={v}" for p, v in consts.items()]
        div = []
        for cfg in compile.get("configs") or []:
            if isinstance(cfg, dict):
                for p, attrs in cfg.items():
                    if any(isinstance(a, (list, tuple)) and a and a[0] == "tt.divisibility"
                           for a in (attrs or [])):
                        div.append(pname(p))
        parts = [", ".join(typed)]
        if cx:
            parts.append("constexpr " + ", ".join(cx))
        if div:
            parts.append("div16 " + ", ".join(div))
        return "; ".join(p for p in parts if p)
    except Exception as e:  # noqa: BLE001
        return f"signature unreadable ({type(e).__name__})"


#: The process's compile log.
LOG = CompileLog()


def install(triton_runtime=None) -> str:
    """`CompileLog.install` on the process's log."""
    return LOG.install(triton_runtime)


def set_native(begin=None, end=None, step=None) -> None:
    LOG.set_native(begin, end, step)


def mark_ready() -> None:
    LOG.mark_ready()


def summary_line() -> str:
    return LOG.summary_line()


def compiles_after_ready() -> list:
    """The compiles inside served steps so far (`CompileRecord` list)."""
    with LOG._lock:  # noqa: SLF001
        return list(LOG.after)
