#!/usr/bin/env python3
"""Plan matrix: what auto-config chooses for each (model, node), compared with a recorded golden.

`tnd-serve --dry-run --assume-node <family>x<count> -- --model <id>` resolves the serving plan on a
CPU host (it reads the checkpoint's config.json). This script runs it over a fixed matrix of models
and nodes and keeps only the two lines that name the choice: the `profile` line and the `layout`
line. `check` fails when a line differs from `tests/plan_matrix.golden.json`, so a change made for
one GPU family that moves another family's plan is caught before a GPU is rented. `update`
rewrites the golden after an intended change.

Usage: python3 scripts/plan_matrix.py check|update [--tnd-serve PATH]
Exit: 0 match (or updated), 1 a plan line differs, 2 the environment failed (no binary, no network).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GOLDEN = REPO / "tests" / "plan_matrix.golden.json"
MODELS = ("Qwen/Qwen2.5-7B-Instruct", "openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B",
          "deepseek-ai/DeepSeek-V4-Flash", "deepseek-ai/DeepSeek-V4.1-Flash", "Qwen/Qwen3.6-35B-A3B")
NODES = ("h100x1", "h200x1", "h100x4", "b200x4", "b300x8")
# The choice lines, without the parts that change on every run (paths, URLs).
_LINE = re.compile(r"auto-config: (?:model \S+ -> (profile \S+)|(layout = .*?)(?: -- |$))")


def plan_lines(binary: Path, model: str, node: str) -> list[str]:
    """The profile and layout choices for one cell, or one line naming why there are none."""
    proc = subprocess.run([str(binary), "--dry-run", "--assume-node", node, "--", "--model", model],
                          capture_output=True, text=True, timeout=120)
    out = []
    for line in (proc.stdout + proc.stderr).splitlines():
        m = _LINE.search(line)
        if m:
            out.append(m.group(1) or m.group(2))
        elif "refused" in line or "FATAL" in line:
            out.append(re.sub(r"\s+", " ", line.split("]", 1)[-1]).strip()[:200])
    return out or [f"no plan lines (exit {proc.returncode})"]


def matrix(binary: Path) -> dict[str, list[str]]:
    return {f"{m} @ {n}": plan_lines(binary, m, n) for m in MODELS for n in NODES}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("check", "update"))
    ap.add_argument("--tnd-serve", default=str(REPO / "build-core" / "tnd-serve"))
    a = ap.parse_args(argv)
    binary = Path(a.tnd_serve)
    if not binary.is_file():
        print(f"plan matrix: no tnd-serve binary at {binary} (build it: scripts/core_set.py local)")
        return 2
    got = matrix(binary)
    if all(v[0].startswith("no plan lines") for v in got.values()):
        print("plan matrix: no cell produced a plan (network to huggingface.co?)")
        return 2
    if a.mode == "update":
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
        print(f"plan matrix: wrote {len(got)} cells to {GOLDEN.relative_to(REPO)}")
        return 0
    if not GOLDEN.is_file():
        print(f"plan matrix: {GOLDEN.relative_to(REPO)} is missing; run `update` once")
        return 2
    want = json.loads(GOLDEN.read_text())
    diffs = [f"{k}: {want.get(k)} -> {got.get(k)}" for k in sorted(set(want) | set(got))
             if want.get(k) != got.get(k)]
    if diffs:
        print("plan matrix: these plans moved (run `update` if the move is intended):")
        print("\n".join(diffs))
        return 1
    print(f"plan matrix: {len(got)} cells match the golden")
    return 0


if __name__ == "__main__":
    sys.exit(main())
