"""tnd.compile_log: a compile inside a served step prints one line and is counted.

Autobench run 20261123123343 (4x B300, DeepSeek-V4-Flash, EP4): rank 1 compiled three
`_compressor_feed_kernel` variants for 51 s inside its first served chunk and logged nothing
for 84 s.

A forced cache miss is driven through Triton's own hook call (`JITFunction._call_hook`, the
call `JITFunction.run` makes around a compile) when Triton is importable, and with the same
keyword arguments when it is not (the CPU CI image has no Triton). CPU only, no skip.
"""
from __future__ import annotations

import io
import os
import sys
import time
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.compile_log import TAG, CompileLog  # noqa: E402


def _kernel():
    """A Triton kernel object, or None without Triton."""
    try:
        import triton
        import triton.language as tl
    except Exception:  # noqa: BLE001
        return None

    @triton.jit
    def _compressor_feed_kernel(x_ptr, base_m, n_rows, RATIO: tl.constexpr):
        pass
    return _compressor_feed_kernel


def _miss(rt, kernel, seconds: float) -> None:
    """One Triton cache miss: the pre-compile hook, a compile of ``seconds``, the post hook."""
    signature = {"x_ptr": "*fp32", "base_m": "i64", "n_rows": "i32", "RATIO": "constexpr"}
    constants = {(3,): 4}
    attrs = {(0,): [["tt.divisibility", 16]]}
    if kernel is not None:
        options = types.SimpleNamespace(num_warps=4, num_ctas=1, num_stages=3,
                                        enable_fp_fusion=True, launch_cooperative_grid=False,
                                        extern_libs=None)
        key = "[('*fp32', 'D'), ('i64', ''), ('i32', '')]" + str(options)
        got = kernel._call_hook(rt.jit_cache_hook, key, signature, 0, constants, options,
                                [attrs], False)
        assert not got, "the pre-compile hook must not ask Triton to skip the compile"
        time.sleep(seconds)
        kernel._call_hook(rt.jit_post_compile_hook, key, signature, 0, constants, options,
                          [attrs], False)
        return
    fn = types.SimpleNamespace(
        name="_compressor_feed_kernel", module=__name__,
        jit_function=types.SimpleNamespace(params=[types.SimpleNamespace(name=n) for n in
                                                   ("x_ptr", "base_m", "n_rows", "RATIO")]))
    kw = dict(key="k1", repr="_compressor_feed_kernel[...]", fn=fn,
              compile={"key": "k1", "signature": signature, "constants": constants,
                       "configs": [attrs]},
              is_manual_warmup=False, already_compiled=False)
    assert not rt.jit_cache_hook(**kw)
    time.sleep(seconds)
    rt.jit_post_compile_hook(**kw)


def _log_with_runtime(prev_pre=None):
    out = io.StringIO()
    log = CompileLog(rank=1, out=out)
    calls = {"begin": 0, "end": 0}
    log.set_native(lambda: calls.__setitem__("begin", calls["begin"] + 1),
                   lambda: calls.__setitem__("end", calls["end"] + 1),
                   lambda: 5066)
    rt = types.SimpleNamespace(jit_cache_hook=prev_pre, jit_post_compile_hook=None)
    log.install(triton_runtime=rt)
    return log, rt, out, calls


def test_a_forced_cache_miss_after_ready_prints_one_line():
    seen = []
    log, rt, out, calls = _log_with_runtime(prev_pre=lambda **kw: seen.append(kw["key"]))
    log.mark_ready()
    _miss(rt, _kernel(), 0.02)
    assert seen, "a hook installed before the log is still called"
    assert len(log.after) == 1 and not log.before
    rec = log.after[0]
    assert rec.kind == "Triton" and rec.name == "_compressor_feed_kernel"
    assert rec.rank == 1 and rec.step == 5066 and rec.seconds >= 0.02
    assert "base_m: i64" in rec.signature and "RATIO=4" in rec.signature
    assert "div16 x_ptr" in rec.signature
    assert calls == {"begin": 1, "end": 1}, "the C++ compile clock brackets the compile"
    lines = [ln for ln in out.getvalue().splitlines() if ln.startswith(TAG)]
    assert len(lines) == 1
    assert "rank 1 step 5066: Triton _compressor_feed_kernel compiled in" in lines[0]
    assert "inside a served step" in lines[0]
    assert "1 compile(s) inside served steps" in log.summary_line()


def test_a_compile_before_ready_is_counted_not_printed():
    log, rt, out, _ = _log_with_runtime()
    _miss(rt, _kernel(), 0.0)
    assert len(log.before) == 1 and not log.after
    assert TAG not in out.getvalue()
    assert log.summary_line().endswith("0 compile(s) inside served steps (0.00 s); "
                                       "1 before ready (%.2f s)" % log.before[0].seconds)


def test_an_earlier_hook_that_skips_the_compile_starts_no_record():
    log, rt, _, calls = _log_with_runtime(prev_pre=lambda **kw: True)
    log.mark_ready()
    got = rt.jit_cache_hook(key="k", repr="", fn=types.SimpleNamespace(name="k"),
                            compile={}, is_manual_warmup=False, already_compiled=False)
    assert got is True, "the earlier hook's answer reaches Triton"
    rt.jit_post_compile_hook(key="k", repr="", fn=types.SimpleNamespace(name="k"),
                             compile={}, is_manual_warmup=False, already_compiled=False)
    assert not log.after and calls["begin"] == 0


# ---- a compile that raises (Triton calls no post-compile hook) ----------------------------
#
# Triton 3.4 `JITFunction.run` and 3.6 `JITFunction._do_compile` call the post-compile hook
# only when `compile` returns. The autotuner drops a config whose compile raises
# (`CompileTimeAssertionFailure`, `PTXASError`) and goes on. Before the fix the C++ clock kept
# that compile in flight forever: every beat then said `compiling=1`, its compile time grew
# with its busy time, and the busy bound could never fire for that rank.


class _Clock:
    """The C++ compile clock (`convoy_compile_begin` / `_end` / `_ns`), in Python."""

    def __init__(self):
        self.in_flight = 0
        self.total = 0.0
        self.since = 0.0

    def begin(self):
        if self.in_flight == 0:
            self.since = time.perf_counter()
        self.in_flight += 1

    def end(self):
        if self.in_flight <= 0:
            return
        self.in_flight -= 1
        if self.in_flight == 0:
            self.total += time.perf_counter() - self.since

    def seconds(self) -> float:
        return self.total + (time.perf_counter() - self.since if self.in_flight else 0.0)


class _CompileError(Exception):
    """Stands in for triton.compiler.errors.CompileTimeAssertionFailure."""


def _clocked_log():
    out = io.StringIO()
    log = CompileLog(rank=1, out=out)
    clock = _Clock()
    log.set_native(clock.begin, clock.end, lambda: 7)
    rt = types.SimpleNamespace(jit_cache_hook=None, jit_post_compile_hook=None)
    log.install(triton_runtime=rt)
    log._triton_async = None  # noqa: SLF001 -- the inline compile path, whatever Triton is here
    log.mark_ready()
    return log, rt, out, clock


def _jit_function(compile_fn):
    """A JITFunction as `create_binder` leaves it: `compile` and `ASTSource` set on it. A
    real Triton kernel when Triton is importable, else a stand-in with the same fields."""
    jf = _kernel()
    if jf is None:
        jf = types.SimpleNamespace(
            params=[types.SimpleNamespace(name=n) for n in ("x_ptr", "base_m", "n_rows",
                                                             "RATIO")])
    jf.compile = compile_fn
    jf.ASTSource = lambda fn, signature, constexprs, attrs: ("src", signature)
    return jf


def _run_miss(rt, jf, key="k-raise"):
    """Triton's cache-miss path, in its order: pre-compile hook, ASTSource, compile, post-
    compile hook. No try/finally, as in Triton: an exception skips the post hook."""
    fn = types.SimpleNamespace(name="_compressor_feed_kernel", module=__name__,
                               jit_function=jf)
    kw = dict(key=key, repr="_compressor_feed_kernel[...]", fn=fn,
              compile={"key": key, "signature": {"x_ptr": "*fp32"}, "constants": {},
                       "configs": [{}]},
              is_manual_warmup=False, already_compiled=False)
    assert not rt.jit_cache_hook(**kw)
    src = jf.ASTSource(jf, {"x_ptr": "*fp32"}, {}, {})
    kernel = jf.compile(src, target=None, options={})
    rt.jit_post_compile_hook(**kw)
    return kernel


def test_a_compile_that_raises_ends_the_clock():
    log, rt, out, clock = _clocked_log()

    def compile_raises(src, target=None, options=None):
        time.sleep(0.02)
        raise _CompileError("static_assert failed: BLOCK_M must divide 64")
    jf = _jit_function(compile_raises)
    # The autotuner's bench: a config whose compile raises is dropped, the run goes on.
    try:
        _run_miss(rt, jf)
    except _CompileError:
        pass
    assert clock.in_flight == 0, "the failed compile left the C++ clock running"
    held = clock.seconds()
    assert 0.02 <= held < 1.0
    time.sleep(0.05)
    assert clock.seconds() == held, "the clock keeps counting after the compile failed"
    assert len(log.after) == 1 and log.after[0].failed.startswith("_CompileError")
    line = [ln for ln in out.getvalue().splitlines() if ln.startswith(TAG)][0]
    assert "_compressor_feed_kernel compile FAILED after" in line and "static_assert" in line
    assert log.summary_line().endswith("; 1 of them failed")
    # The next compile of the same kernel succeeds and is bracketed once, as before.
    jf.compile = lambda src, target=None, options=None: "kernel"
    assert _run_miss(rt, jf, key="k-ok") == "kernel"
    assert clock.in_flight == 0 and len(log.after) == 2 and not log.after[1].failed


def test_a_compile_left_open_closes_at_the_next_compile_on_its_thread():
    # A JITFunction with no `compile` attribute to guard (a Triton that names it otherwise):
    # its failure leaves the compile open, and the next pre-compile hook on the thread
    # closes it before it opens its own.
    log, rt, _, clock = _clocked_log()
    fn = types.SimpleNamespace(name="_feed", module=__name__, jit_function=None)
    kw = dict(repr="", fn=fn, compile={}, is_manual_warmup=False, already_compiled=False)
    rt.jit_cache_hook(key="a", **kw)  # its compile raises; no post-compile hook follows
    assert clock.in_flight == 1
    rt.jit_cache_hook(key="b", **kw)
    assert clock.in_flight == 1, "the stale compile closed, the new one is open"
    rt.jit_post_compile_hook(key="b", **kw)
    assert clock.in_flight == 0
    assert [bool(r.failed) for r in log.after] == [True, False]
    # A late post-compile hook for the closed compile ends nothing twice.
    rt.jit_post_compile_hook(key="a", **kw)
    assert clock.in_flight == 0 and len(log.after) == 2


def test_a_second_install_does_not_chain_the_triton_hook_twice():
    # serve.py calls install() before model load and again after it. Before the fix the
    # second call chained a second pre-compile hook, and every compile after ready printed
    # a false "compile FAILED" line from the outer hook's stale-close.
    log, rt, out, clock = _clocked_log()
    hook = rt.jit_cache_hook
    log.install(triton_runtime=rt)
    assert rt.jit_cache_hook is hook, "the second install wrapped the Triton hook again"
    jf = _jit_function(lambda src, target=None, options=None: "kernel")
    assert _run_miss(rt, jf, key="k-twice") == "kernel"
    assert clock.in_flight == 0
    assert [bool(r.failed) for r in log.after] == [False]
    assert "FAILED" not in out.getvalue()
    assert not log.summary_line().endswith("failed")


def test_an_async_compile_opens_no_record():
    # Triton 3.6 AsyncCompileMode: the compile runs on a pool thread and the post-compile
    # hook runs only for a compile that succeeds. No record opens, so a failed one cannot
    # leave the clock running.
    log, rt, _, clock = _clocked_log()
    log._triton_async = lambda: object()  # noqa: SLF001 -- an AsyncCompileMode is active

    def compile_raises(src, target=None, options=None):
        raise _CompileError("ptxas error")
    try:
        _run_miss(rt, _jit_function(compile_raises))
    except _CompileError:
        pass
    assert clock.in_flight == 0 and not log.after


# ---- autobench run 20261124082801: rank 1's step 3193 --------------------------------------
#
# Ranks 0, 2 and 3 compiled three `_compressor_feed_kernel` variants (21.3-21.5 s) in step
# 3193. Rank 1 logged three compiles there, disk-cache hits of 0.00 s each, and was busy
# 21.9 s; the coordinator read "4 ms of it compiling" and aborted the group. Rank 1 did not
# compile the feed kernel: its step ran the 0-16k context band (the peers' the 64k-128k band),
# and its forward ended 76 ms after theirs, blocked in the MoE exchange. The first test
# replays its compiles in their order and shows each was bracketed, so the compile log did not
# lose them (it passes on the old code too). The wait is charged where it lives: rank 0's
# coordinator counts the progress of every rank a round waits for
# (tests/convoy/test_convoy_coordinator.cpp, ARankBlockedOnACompilingPeerIsWaitedFor).


def _hit(rt, name: str, key: str) -> None:
    """One Triton cache miss whose compile is a disk-cache hit: the pre-compile hook, a
    compile that returns at once, the post-compile hook."""
    jf = types.SimpleNamespace(params=[types.SimpleNamespace(name="x_ptr")])
    jf.compile = lambda src, target=None, options=None: "kernel"
    jf.ASTSource = lambda fn, signature, constexprs, attrs: ("src", signature)
    fn = types.SimpleNamespace(name=name, module=__name__, jit_function=jf)
    kw = dict(key=key, repr=f"{name}[...]", fn=fn,
              compile={"key": key, "signature": {"x_ptr": "*bf16"}, "constants": {},
                       "configs": [{}]},
              is_manual_warmup=False, already_compiled=False)
    assert not rt.jit_cache_hook(**kw)
    jf.compile(jf.ASTSource(jf, {}, {}, {}), target=None, options={})
    rt.jit_post_compile_hook(**kw)


def test_rank_1s_compiles_in_step_3193_are_each_bracketed():
    out = io.StringIO()
    log = CompileLog(rank=1, out=out)
    clock = _Clock()
    pairs = {"begin": 0, "end": 0}
    step = {"n": 3192}

    def begin():
        pairs["begin"] += 1
        clock.begin()

    def end():
        pairs["end"] += 1
        clock.end()
    log.set_native(begin, end, lambda: step["n"])
    rt = types.SimpleNamespace(jit_cache_hook=None, jit_post_compile_hook=None)
    log.install(triton_runtime=rt)
    log._triton_async = None  # noqa: SLF001 -- the inline compile path
    log.mark_ready()
    _hit(rt, "_mx4_pack_kernel", "k-mx4")
    step["n"] = 3193
    _hit(rt, "_index_score_gather_kernel", "k-gather")
    _hit(rt, "_combine_prefix_kernel", "k-combine")
    assert pairs == {"begin": 3, "end": 3} and clock.in_flight == 0
    assert [(r.name, r.step, bool(r.failed)) for r in log.after] == [
        ("_mx4_pack_kernel", 3192, False), ("_index_score_gather_kernel", 3193, False),
        ("_combine_prefix_kernel", 3193, False)]
    assert "FAILED" not in out.getvalue()
    assert log.summary_line().startswith(f"{TAG} rank 1: 3 compile(s) inside served steps")


def _fake_deep_gemm(compile_s: float, clock: "_Clock"):
    """A DeepGEMM 2.x module: no ``deep_gemm.jit.compiler``; its GEMM compiles inside the
    call (``compile_s``) and reports whether the compile clock was running meanwhile."""
    mod = types.ModuleType("deep_gemm")
    seen = []

    def fp8_fp4_gemm_nt(a, b, out=None):
        seen.append(clock.in_flight)
        time.sleep(compile_s)
        return "out"

    def get_num_sms():
        return 148
    mod.fp8_fp4_gemm_nt = fp8_fp4_gemm_nt
    mod.get_num_sms = get_num_sms
    mod.get_mqa_logits_metadata = lambda *a: "meta"
    return mod, seen


def test_a_deep_gemm_2_call_counts_on_the_compile_clock_under_ep(monkeypatch):
    # DeepGEMM 2.x compiles in C++ inside the call (no hook). Under EP the call itself is
    # bracketed: a rank inside it counts as compiling, so as making progress. Fails on the
    # old code, which left such a compile as unexplained busy time.
    import tnd.compile_log as cl
    monkeypatch.setenv("TND_EP_WORLD_SIZE", "4")
    monkeypatch.setattr(cl, "DEEP_GEMM_LONG_CALL_S", 0.03)
    out = io.StringIO()
    log = CompileLog(rank=1, out=out)
    clock = _Clock()
    log.set_native(clock.begin, clock.end, lambda: 3193)
    mod, seen = _fake_deep_gemm(0.05, clock)
    monkeypatch.setitem(sys.modules, "deep_gemm", mod)
    hooks = log.install(triton_runtime=types.SimpleNamespace(jit_cache_hook=None,
                                                             jit_post_compile_hook=None))
    assert "DeepGEMM (2 calls bracketed" in hooks, hooks
    assert mod.get_num_sms() == 148 and not hasattr(mod.get_num_sms, "__wrapped__")
    log.mark_ready()
    assert mod.fp8_fp4_gemm_nt(1, 2) == "out"
    assert seen == [1], "the compile clock ran during the call"
    assert clock.in_flight == 0 and clock.seconds() >= 0.05
    assert mod.get_mqa_logits_metadata() == "meta" and len(log.after) == 1
    rec = log.after[0]
    assert rec.kind == "DeepGEMM call" and rec.name == "fp8_fp4_gemm_nt" and rec.step == 3193
    assert "DeepGEMM fp8_fp4_gemm_nt held the host" in out.getvalue()
    # A second install brackets nothing twice.
    log._installed.pop("DeepGEMM")  # noqa: SLF001 -- force the walk again
    log._install_deep_gemm()  # noqa: SLF001
    assert mod.fp8_fp4_gemm_nt.__wrapped__.__name__ == "fp8_fp4_gemm_nt"
    mod.fp8_fp4_gemm_nt(1, 2)
    assert seen == [1, 1], "one bracket, not two"


def test_deep_gemm_2_calls_stay_unbracketed_outside_ep(monkeypatch):
    monkeypatch.delenv("TND_EP_WORLD_SIZE", raising=False)
    log = CompileLog(rank=0, out=io.StringIO())
    clock = _Clock()
    log.set_native(clock.begin, clock.end, lambda: 0)
    mod, seen = _fake_deep_gemm(0.0, clock)
    gemm = mod.fp8_fp4_gemm_nt
    monkeypatch.setitem(sys.modules, "deep_gemm", mod)
    hooks = log.install(triton_runtime=types.SimpleNamespace(jit_cache_hook=None,
                                                             jit_post_compile_hook=None))
    assert mod.fp8_fp4_gemm_nt is gemm
    assert "bracketed only under EP" in hooks
