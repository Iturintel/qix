"""The requested-vs-captured bucket diagnostic must read a runner that has
actually captured.

`GenerationModelRunner.__init__` logs an ERROR when `max_num_seqs` exceeds the
largest CUDA-graph bucket that really captured. The check is only meaningful
after capture has run: `CUDAGraphRunner.__init__` captures nothing, so a check
placed next to the constructor reads an empty tuple and takes the
"NO decode CUDA graph captured" branch on every healthy startup.

These tests are GPU-free. They read the source rather than launching a runner,
because the failure is an ordering property of `__init__` and reproducing it
live needs a CUDA build.
"""
import ast
import pathlib

import pytest

_PY = pathlib.Path(__file__).resolve().parents[1] / "python" / "tnd"
_MODEL_RUNNER = _PY / "model_runner.py"
_CUDA_GRAPH = _PY / "cuda_graph.py"


def _func(path, cls_name, func_name):
    tree = ast.parse(path.read_text())
    cls = next(n for n in ast.walk(tree)
               if isinstance(n, ast.ClassDef) and n.name == cls_name)
    return next(f for f in cls.body
                if isinstance(f, ast.FunctionDef) and f.name == func_name)


def test_runner_init_captures_nothing():
    """CUDAGraphRunner.__init__ must not capture — the premise of the bug."""
    init = _func(_CUDA_GRAPH, "CUDAGraphRunner", "__init__")

    captures = [
        n.func.attr for n in ast.walk(init)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and "capture" in n.func.attr
    ]
    assert captures == [], f"__init__ unexpectedly captures: {captures}"

    # ...and it leaves every graph bank empty.
    banks = {}
    for node in ast.walk(init):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Attribute):
            name = node.target.attr
            if name.startswith("_graphs"):
                banks[name] = node.value
    assert banks, "no _graphs* assignments found in __init__"
    for name, value in banks.items():
        assert isinstance(value, ast.Dict) and not value.keys, \
            f"{name} is not initialised to an empty dict"


def test_captured_buckets_is_empty_when_no_bank_is_populated():
    """The property itself returns () for a freshly constructed runner."""
    cuda_graph = pytest.importorskip("tnd.cuda_graph")
    runner = object.__new__(cuda_graph.CUDAGraphRunner)
    runner._mla_template = None
    runner._fi_template = None
    runner._graphs = {}
    runner._graphs_fi = {}
    runner._graphs_mla = {}
    assert runner.captured_buckets == ()


def test_diagnostic_reads_captured_buckets_after_capture_all():
    """The check must come AFTER capture, or it reads an empty tuple."""
    init = _func(_MODEL_RUNNER, "GenerationModelRunner", "__init__")

    reads = [n.lineno for n in ast.walk(init)
             if isinstance(n, ast.Attribute) and n.attr == "captured_buckets"]
    captures = [n.lineno for n in ast.walk(init)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "capture_all"]

    assert reads, "no captured_buckets read in GenerationModelRunner.__init__"
    assert captures, "no capture_all call in GenerationModelRunner.__init__"
    assert min(reads) > min(captures), (
        f"captured_buckets is read at line {min(reads)} but the first "
        f"capture_all is at line {min(captures)} — the check runs before "
        f"anything has been captured and always sees an empty tuple"
    )


def test_diagnostic_is_silent_for_a_healthy_runner():
    """Run the real check source against a runner that captured every bucket."""
    init = _func(_MODEL_RUNNER, "GenerationModelRunner", "__init__")

    stmts, take = [], False
    # The check is the `_got = ...` assignment plus the If that follows it,
    # both direct children of some block inside __init__.
    for parent in ast.walk(init):
        body = getattr(parent, "body", None)
        if not isinstance(body, list):
            continue
        for i, stmt in enumerate(body):
            if (isinstance(stmt, ast.Assign)
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "_got"):
                stmts = [stmt, body[i + 1]]
                take = True
                break
        if take:
            break
    assert take, "could not locate the `_got` diagnostic block"
    assert isinstance(stmts[1], ast.If), "the `_got` assignment is not followed by an if"

    errors = []

    class _Logger:
        def error(self, msg, *args):
            errors.append(msg % args if args else msg)

    class _Runner:
        def __init__(self, max_batch_size, captured):
            self.max_batch_size = max_batch_size
            self.buckets = (1, 2, 4, 8, 16, 32, 64, 128, max_batch_size)
            self.captured_buckets = captured

    class _Self:
        def __init__(self, runner):
            self._graph_runner = runner

    src = "\n".join(ast.unparse(s) for s in stmts)
    code = compile(src, "<diagnostic>", "exec")

    # Healthy: every requested bucket captured -> silent.
    healthy = _Runner(128, (1, 2, 4, 8, 16, 32, 64, 128))
    exec(code, {"self": _Self(healthy), "logger": _Logger(),
                "max_batch_size": 128})
    assert errors == [], f"healthy runner logged an error: {errors}"

    # Over-subscribed: bucket 256 failed to capture -> must complain.
    errors.clear()
    broken = _Runner(256, (1, 2, 4, 8, 16, 32, 64, 128))
    exec(code, {"self": _Self(broken), "logger": _Logger(),
                "max_batch_size": 256})
    assert len(errors) == 1 and "exceeds the largest bucket" in errors[0], errors

    # Nothing captured at all -> must complain.
    errors.clear()
    empty = _Runner(128, ())
    exec(code, {"self": _Self(empty), "logger": _Logger(),
                "max_batch_size": 128})
    assert len(errors) == 1 and "NO decode CUDA graph captured" in errors[0], errors
