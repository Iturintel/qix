"""No CUDA-graph decision code left in the model and runner files (AST check).

§10.13 test 17. The C++ graph planner
(csrc/core/graph_planner.{h,cpp}) prices covers, fits costs, picks new sizes,
retires recordings and flips a disproved choice; the Python runners only
execute its plans (tnd/graph_family.py). These names were that decision code in
Python (G2) and must not come back.
"""
from __future__ import annotations

import ast
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["python/tnd/models/deepseek_v4_runner.py", "python/tnd/cuda_graph.py",
         "python/tnd/model_runner.py", "python/tnd/graph_family.py", "python/tnd/graph_fit.py"]
FORBIDDEN = {"best_cover", "cover_cost", "interp_cost", "best_new_bucket", "OnlineFit", "lstsq",
             "explore", "_plan_pays", "_graph_decision", "_cut_prompt", "_pf_price",
             "note_eager", "eager_cost", "graph_cost", "time_call", "time_eager", "r_minus_p",
             "expected_ms", "ROUTES", "RouteLog", "_graph_fits", "_adapt"}


def _names(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            yield node.id
        elif isinstance(node, ast.Attribute):
            yield node.attr
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.name
        elif isinstance(node, ast.alias):
            yield node.name
            if node.asname:
                yield node.asname


def test_no_decision_code_in_the_runners():
    for rel in FILES:
        with open(os.path.join(_ROOT, rel)) as f:
            tree = ast.parse(f.read(), rel)
        found = sorted(FORBIDDEN & set(_names(tree)))
        assert not found, f"{rel} still names {found}"
