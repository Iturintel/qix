"""Pull constants and pure functions out of the fp8 kernel source, by `ast`.

WHY THE TESTS READ SOURCE INSTEAD OF IMPORTING
`python/tnd/kernels/fp8_linear_triton.py` imports `triton` at module scope, and
every CI host in this repo is CPU-only with neither `triton` nor `torch`. A test
gated behind importing that module therefore never runs. Several properties in
it are pure integer arithmetic — tile sizes dividing the 128-wide scale block,
the quantiser's rounding — and those are exactly the properties whose violation
is SILENTLY wrong rather than loud. So the tests parse the file and execute just
the nodes they need.

WHY THIS HELPER EXISTS
`FP8_BLOCK` used to be assigned in the kernel file. #758 moved it to the
triton-free sibling `fp8_linear_module.py` and left a re-export behind, which is
the right change — but two extractors were looking for a module-level
`FP8_BLOCK = 128` that is now an `ImportFrom`, and both broke. They broke
differently, which is the real argument for one shared reader:

  * `test_fp8_blockfp8_linear.TileConfigTest` used `next(...)` and died on a
    bare `StopIteration` with no message, pointing at a line that looks fine.
  * `test_sglang_tnd_bf16_blockfp8._load_quantiser_ns` had a proper guard and
    would have said so — but it is skipped without `torch`, so on CPU CI it
    reported nothing at all.

Importing the sibling directly is not the fix: it imports `torch`, which is the
thing these tests exist to avoid needing.
"""

from __future__ import annotations

import ast
import os

_KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "python", "tnd", "kernels")
KERNEL_SRC = os.path.join(_KERNELS, "fp8_linear_triton.py")


def _parse(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as fh:
        return ast.parse(fh.read())


def _module_path(dotted: str) -> str | None:
    """`tnd.kernels.fp8_linear_module` -> that file, if it is a kernels sibling.

    Deliberately narrow. Following an arbitrary import would turn a test helper
    into a module loader; the only re-export these tests need to chase is one
    within this package.
    """
    leaf = dotted.rsplit(".", 1)[-1]
    cand = os.path.join(_KERNELS, leaf + ".py")
    return cand if os.path.isfile(cand) else None


def collect(assigns: set[str] = frozenset(),
            funcs: set[str] = frozenset(),
            src: str = KERNEL_SRC) -> list[ast.stmt]:
    """Module-level nodes defining `assigns` and `funcs`, in source order.

    A name that `src` only re-exports is chased to the sibling that assigns it,
    so a constant moving between modules is a no-op here instead of a break.
    Raises with the names it could not find — never returns a short list, which
    would surface later as a `KeyError` a long way from the cause.
    """
    tree = _parse(src)
    nodes: list[ast.stmt] = []
    seen: set[str] = set()

    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") in assigns):
            nodes.append(node)
            seen.add(node.targets[0].id)
        elif isinstance(node, ast.FunctionDef) and node.name in funcs:
            nodes.append(node)
            seen.add(node.name)

    missing = (set(assigns) | set(funcs)) - seen
    # Anything still missing may be re-exported. Chase each `from ... import X`
    # that mentions it, and take the assignment from the defining module.
    for node in tree.body:
        if not missing or not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        wanted = {a.asname or a.name for a in node.names} & missing
        if not wanted:
            continue
        path = _module_path(node.module)
        if path is None:
            continue
        for sub in _parse(path).body:
            if (isinstance(sub, ast.Assign)
                    and getattr(sub.targets[0], "id", "") in wanted):
                nodes.insert(0, sub)          # constants first; functions may use them
                seen.add(sub.targets[0].id)
        missing = (set(assigns) | set(funcs)) - seen

    if missing:
        raise AssertionError(
            f"could not extract {sorted(missing)} from {os.path.basename(src)} "
            "or the kernels sibling it re-exports them from. If one of these "
            "moved again, teach `tests/_blockfp8_source_extract.py` where it went — "
            "do not re-add a duplicate definition to the kernel file.")
    return nodes


def namespace(assigns: set[str] = frozenset(),
              funcs: set[str] = frozenset(),
              src: str = KERNEL_SRC,
              extra_globals: dict | None = None) -> dict:
    """`collect`, executed. The returned dict holds exactly what was asked for."""
    ns: dict = dict(extra_globals or {})
    exec(compile(ast.Module(body=collect(assigns, funcs, src), type_ignores=[]),
                 f"<{os.path.basename(src)}:extract>", "exec"), ns)
    return ns
