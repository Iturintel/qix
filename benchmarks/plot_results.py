#!/usr/bin/env python3
"""Plot benchmark result files: one image per file, one line per engine, x = concurrency.

    python3 benchmarks/plot_results.py [benchmarks/results/*.json] [--out-dir plots/]

A result file (`benchmarks/results/*.json`) holds one run: every engine measured on the same node in the same run.
Its `engines` map holds, per engine, one record per concurrency with `concurrency`, `gen_tok_s`, `req_s`,
`ttft_p50_ms`, `ttft_p99_ms`, `itl_p50_ms` and `itl_p99_ms` (`benchmarks/README.md` has the full schema).

Each image has four panels: output tokens per second, requests per second, time to first token (p50 solid,
p99 dashed) and inter-token latency (p50 solid, p99 dashed). Throughput alone misleads for a change that moves the
batch size, so the latency panels are always drawn. Needs matplotlib.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

PANELS = [
    ("gen_tok_s", None, "output tokens/s", False),
    ("req_s", None, "requests/s", False),
    ("ttft_p50_ms", "ttft_p99_ms", "TTFT ms (p50, p99 dashed)", True),
    ("itl_p50_ms", "itl_p99_ms", "ITL ms (p50, p99 dashed)", True),
]


def load(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data.get("engines"), dict) or not data["engines"]:
        raise ValueError(f"{path}: no 'engines' map")
    return data


def plot(data: dict, out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(PANELS), figsize=(5 * len(PANELS), 4))
    for engine, cells in sorted(data["engines"].items()):
        cells = sorted(cells, key=lambda c: c["concurrency"])
        xs = [c["concurrency"] for c in cells]
        for ax, (key, p99, label, log) in zip(axes, PANELS):
            line, = ax.plot(xs, [c.get(key) for c in cells], marker="o", label=engine)
            if p99:
                ax.plot(xs, [c.get(p99) for c in cells], linestyle="--", color=line.get_color())
            ax.set_xscale("log", base=2)
            if log:
                ax.set_yscale("log")
            ax.set_xlabel("concurrency")
            ax.set_title(label)
            ax.grid(True, alpha=0.3)
    axes[0].legend()
    fig.suptitle(f"{data.get('model', '?')} on {data.get('gpus', '?')}: {data.get('date', '')} "
                 f"(run {data.get('run_id', '?')})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", help="result files (default: benchmarks/results/*.json)")
    ap.add_argument("--out-dir", default="plots", help="where the PNG files go (default: plots/)")
    args = ap.parse_args(argv)
    files = args.files or sorted(glob.glob(os.path.join(here, "results", "*.json")))
    if not files:
        print("plot_results: no result files", file=sys.stderr)
        return 2
    os.makedirs(args.out_dir, exist_ok=True)
    for path in files:
        try:
            data = load(path)
        except (OSError, ValueError) as exc:
            print(f"plot_results: {exc}", file=sys.stderr)
            return 1
        out = os.path.join(args.out_dir, os.path.splitext(os.path.basename(path))[0] + ".png")
        plot(data, out)
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
