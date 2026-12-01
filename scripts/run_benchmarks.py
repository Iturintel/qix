#!/usr/bin/env python3
"""
Unified Benchmark Runner for TensorNativeDriver.

Discovers and runs all C++ and Python benchmarks, aggregates results,
checks PRD success criteria, and generates a consolidated report.

Usage:
    python3 scripts/run_benchmarks.py [--build-dir DIR] [--skip-python] [--skip-cuda] [--verbose]

Exit codes:
    0 — All benchmarks ran (pass/fail noted in report)
    1 — Benchmark execution failure (binary missing, crash, etc.)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
TESTS_DIR = PROJECT_ROOT / "tests"

# ============================================================================
# PRD success criteria for the phase-1 hugepages work
# ============================================================================

PRD_CRITERIA = {
    "correctness_loss_pct": 1.0,       # Loss within 1% of baseline
    "peak_memory_reduction_pct": 20.0, # >= 20% peak memory reduction
    "throughput_improvement_pct": 10.0, # >= 10% throughput improvement
    "alloc_latency_speedup": 5.0,      # p99 >= 5x faster than cudaMalloc
}


# ============================================================================
# Environment Detection
# ============================================================================

def detect_cuda() -> bool:
    """Check if CUDA is available via nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return result.returncode == 0 and len(result.stdout.strip()) > 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def detect_pytorch() -> bool:
    """Check if PyTorch with CUDA is importable."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import torch; assert torch.cuda.is_available()"],
            capture_output=True, text=True, timeout=15,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def discover_benchmarks(build_dir: Path, has_cuda: bool, has_pytorch: bool
                         ) -> Tuple[List[dict], List[dict]]:
    """Discover available C++ and Python benchmark binaries."""
    cpp_benchmarks = []
    py_benchmarks = []

    # C++ benchmarks (host-only)
    host_benches = [
        {"name": "alloc_latency",  "binary": "bench_alloc_latency",  "cuda": False},
        {"name": "fragmentation",  "binary": "bench_fragmentation",  "cuda": False},
    ]

    # C++ benchmarks (CUDA required)
    cuda_benches = [
        {"name": "vmm_allocator",    "binary": "bench_vmm_allocator",    "cuda": True},
        {"name": "transfer_engine",  "binary": "bench_transfer_engine",  "cuda": True},
        {"name": "paged_attention",  "binary": "bench_paged_attention",  "cuda": True},
        {"name": "hot_dispatch",     "binary": "bench_hot_dispatch",     "cuda": True},
        {"name": "tlb_pressure",     "binary": "bench_tlb_pressure",     "cuda": True},
    ]

    for bench in host_benches:
        binary_path = build_dir / bench["binary"]
        if binary_path.exists():
            bench["path"] = str(binary_path)
            cpp_benchmarks.append(bench)

    if has_cuda:
        for bench in cuda_benches:
            binary_path = build_dir / bench["binary"]
            if binary_path.exists():
                bench["path"] = str(binary_path)
                cpp_benchmarks.append(bench)

    # Python benchmarks
    py_bench_files = [
        {"name": "e2e_proof",     "script": "tests/benchmarks/bench_e2e_proof.py",
         "needs_pytorch": True, "needs_cuda": True},
    ]

    for bench in py_bench_files:
        script_path = PROJECT_ROOT / bench["script"]
        if not script_path.exists():
            continue
        if bench.get("needs_pytorch") and not has_pytorch:
            continue
        if bench.get("needs_cuda") and not has_cuda:
            continue
        bench["path"] = str(script_path)
        py_benchmarks.append(bench)

    return cpp_benchmarks, py_benchmarks


# ============================================================================
# Benchmark Execution
# ============================================================================

def run_cpp_benchmark(bench: dict, results_dir: Path, verbose: bool) -> dict:
    """Run a C++ benchmark binary, capture JSON output."""
    name = bench["name"]
    binary = bench["path"]
    json_path = results_dir / f"bench_{name}.json"

    env = os.environ.copy()
    env["TND_BENCH_JSON"] = str(json_path)

    print(f"  [{name}] Running {os.path.basename(binary)}...", end=" ", flush=True)

    try:
        result = subprocess.run(
            [binary],
            capture_output=True,
            text=True,
            timeout=600,  # 10 min max
            env=env,
        )
    except subprocess.TimeoutExpired:
        print("TIMEOUT")
        return {"name": name, "status": "timeout", "error": "Timed out after 600s"}
    except Exception as e:
        print(f"ERROR: {e}")
        return {"name": name, "status": "error", "error": str(e)}

    if verbose:
        if result.stdout:
            for line in result.stdout.strip().split("\n"):
                print(f"    | {line}")
        if result.stderr:
            for line in result.stderr.strip().split("\n"):
                print(f"    ! {line}")

    if result.returncode != 0:
        print(f"FAIL (exit={result.returncode})")
        return {
            "name": name,
            "status": "failed",
            "exit_code": result.returncode,
            "stderr": result.stderr[-500:] if result.stderr else "",
        }

    # Read JSON output
    json_data = {}
    if json_path.exists():
        try:
            with open(json_path) as f:
                json_data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            json_data = {"parse_error": str(e)}

    print("OK")
    return {"name": name, "status": "ok", "data": json_data}


def run_python_benchmark(bench: dict, build_dir: Path, results_dir: Path,
                          verbose: bool) -> dict:
    """Run a Python benchmark script."""
    name = bench["name"]
    script = bench["path"]

    print(f"  [{name}] Running {os.path.basename(script)}...", end=" ", flush=True)

    env = os.environ.copy()
    env["TND_BUILD_DIR"] = str(build_dir)
    env["TND_PROJECT_ROOT"] = str(PROJECT_ROOT)
    # Add build dir to PYTHONPATH for tensor_native_driver package
    pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{build_dir}:{PROJECT_ROOT}:{pythonpath}"

    try:
        result = subprocess.run(
            [sys.executable, script],
            capture_output=True,
            text=True,
            timeout=900,  # 15 min for Python benchmarks
            env=env,
            cwd=str(build_dir),
        )
    except subprocess.TimeoutExpired:
        print("TIMEOUT")
        return {"name": name, "status": "timeout", "error": "Timed out after 900s"}
    except Exception as e:
        print(f"ERROR: {e}")
        return {"name": name, "status": "error", "error": str(e)}

    if verbose:
        if result.stdout:
            for line in result.stdout.strip().split("\n")[-20:]:
                print(f"    | {line}")
        if result.stderr:
            for line in result.stderr.strip().split("\n")[-10:]:
                print(f"    ! {line}")

    if result.returncode != 0:
        print(f"FAIL (exit={result.returncode})")
        return {
            "name": name,
            "status": "failed",
            "exit_code": result.returncode,
            "stderr": result.stderr[-500:] if result.stderr else "",
        }

    # Try to find JSON results from known locations
    json_data = {}
    known_json_files = {
        "e2e_proof": results_dir / "bench_e2e_proof.json",
    }
    json_file = known_json_files.get(name)
    if json_file and json_file.exists():
        try:
            with open(json_file) as f:
                json_data = json.load(f)
        except (json.JSONDecodeError, OSError):
            pass

    print("OK")
    return {"name": name, "status": "ok", "data": json_data}


# ============================================================================
# PRD Criteria Checking
# ============================================================================

def check_prd_criteria(all_results: Dict[str, dict]) -> List[dict]:
    """Evaluate PRD success criteria against benchmark results."""
    checks = []

    # 1. Correctness: loss within 1% of baseline
    e2e = all_results.get("e2e_proof", {})
    e2e_data = e2e.get("data", {})
    by_mode = e2e_data.get("by_mode", {})
    default_results = by_mode.get("default", {})
    tnd_mempool_results = by_mode.get("tnd_mempool", {})

    if default_results and tnd_mempool_results:
        # Find common batch sizes with valid results
        for bs_str, default_r in default_results.items():
            if "error" in default_r:
                continue
            tnd_r = tnd_mempool_results.get(bs_str)
            if not tnd_r or "error" in tnd_r:
                continue

            default_loss = default_r.get("final_loss", 0)
            tnd_loss = tnd_r.get("final_loss", 0)

            if default_loss > 0:
                pct_diff = abs(tnd_loss - default_loss) / abs(default_loss) * 100
                passed = pct_diff <= PRD_CRITERIA["correctness_loss_pct"]
                checks.append({
                    "criterion": "Correctness (loss within 1%)",
                    "target": f"<= {PRD_CRITERIA['correctness_loss_pct']}%",
                    "actual": f"{pct_diff:.2f}%",
                    "detail": f"batch={bs_str}: default={default_loss:.6f}, tnd={tnd_loss:.6f}",
                    "passed": passed,
                })
                break  # Only need one comparison
    else:
        checks.append({
            "criterion": "Correctness (loss within 1%)",
            "target": f"<= {PRD_CRITERIA['correctness_loss_pct']}%",
            "actual": "N/A",
            "detail": "E2E proof benchmark not available",
            "passed": None,
        })

    # 2. Peak memory reduction >= 20%
    if default_results and tnd_mempool_results:
        for bs_str, default_r in default_results.items():
            if "error" in default_r:
                continue
            tnd_r = tnd_mempool_results.get(bs_str)
            if not tnd_r or "error" in tnd_r:
                continue

            default_peak = default_r.get("peak_memory_mb", 0)
            tnd_peak = tnd_r.get("peak_memory_mb", 0)

            if default_peak > 0:
                reduction = (default_peak - tnd_peak) / default_peak * 100
                passed = reduction >= PRD_CRITERIA["peak_memory_reduction_pct"]
                checks.append({
                    "criterion": "Peak memory reduction >= 20%",
                    "target": f">= {PRD_CRITERIA['peak_memory_reduction_pct']}%",
                    "actual": f"{reduction:.1f}%",
                    "detail": f"batch={bs_str}: default={default_peak:.0f}MB, tnd={tnd_peak:.0f}MB",
                    "passed": passed,
                })
                break
    else:
        checks.append({
            "criterion": "Peak memory reduction >= 20%",
            "target": f">= {PRD_CRITERIA['peak_memory_reduction_pct']}%",
            "actual": "N/A",
            "detail": "E2E proof benchmark not available",
            "passed": None,
        })

    # 3. Throughput improvement >= 10%
    if default_results and tnd_mempool_results:
        for bs_str, default_r in default_results.items():
            if "error" in default_r:
                continue
            tnd_r = tnd_mempool_results.get(bs_str)
            if not tnd_r or "error" in tnd_r:
                continue

            default_step = default_r.get("step_mean_ms", 0)
            tnd_step = tnd_r.get("step_mean_ms", 0)

            if default_step > 0 and tnd_step > 0:
                # Throughput improvement = default is slower = positive
                improvement = (default_step - tnd_step) / default_step * 100
                passed = improvement >= PRD_CRITERIA["throughput_improvement_pct"]
                checks.append({
                    "criterion": "Throughput improvement >= 10%",
                    "target": f">= {PRD_CRITERIA['throughput_improvement_pct']}%",
                    "actual": f"{improvement:.1f}%",
                    "detail": f"batch={bs_str}: default={default_step:.1f}ms, tnd={tnd_step:.1f}ms",
                    "passed": passed,
                })
                break
    else:
        checks.append({
            "criterion": "Throughput improvement >= 10%",
            "target": f">= {PRD_CRITERIA['throughput_improvement_pct']}%",
            "actual": "N/A",
            "detail": "E2E proof benchmark not available",
            "passed": None,
        })

    # 4. Alloc latency p99 >= 5x faster than cudaMalloc
    vmm = all_results.get("vmm_allocator", {})
    vmm_data = vmm.get("data", {})
    vmm_entries = vmm_data.get("vmm", [])
    cuda_entries = vmm_data.get("cudaMalloc", [])

    if vmm_entries and cuda_entries:
        # Compare p99 across all sizes, take worst ratio
        speedups = []
        for v, c in zip(vmm_entries, cuda_entries):
            if v.get("alloc_p99_ns", 0) > 0:
                speedup = c.get("alloc_p99_ns", 0) / v["alloc_p99_ns"]
                speedups.append(speedup)

        if speedups:
            min_speedup = min(speedups)
            avg_speedup = sum(speedups) / len(speedups)
            passed = min_speedup >= PRD_CRITERIA["alloc_latency_speedup"]
            checks.append({
                "criterion": "Alloc latency p99 >= 5x faster",
                "target": f">= {PRD_CRITERIA['alloc_latency_speedup']}x",
                "actual": f"min={min_speedup:.1f}x, avg={avg_speedup:.1f}x",
                "detail": f"Across {len(speedups)} size classes",
                "passed": passed,
            })
    else:
        checks.append({
            "criterion": "Alloc latency p99 >= 5x faster",
            "target": f">= {PRD_CRITERIA['alloc_latency_speedup']}x",
            "actual": "N/A",
            "detail": "VMM allocator benchmark not available",
            "passed": None,
        })

    # 5. Benchmarks automated via single command
    checks.append({
        "criterion": "Benchmarks automated (make benchmark)",
        "target": "Single command",
        "actual": "Yes",
        "detail": "This script provides `make benchmark` / `python3 scripts/run_benchmarks.py`",
        "passed": True,
    })

    return checks


# ============================================================================
# Report Generation
# ============================================================================

def generate_report(all_results: Dict[str, dict], prd_checks: List[dict],
                     has_cuda: bool, has_pytorch: bool,
                     total_duration: float) -> str:
    """Generate a Markdown report of all benchmark results."""
    lines = []
    lines.append("# Milestone 1.8: Comprehensive Benchmark Results\n")
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Total runtime: {total_duration:.1f}s\n")

    # Environment
    lines.append("## Environment\n")
    lines.append(f"- **CUDA available**: {'Yes' if has_cuda else 'No'}")
    lines.append(f"- **PyTorch available**: {'Yes' if has_pytorch else 'No'}")
    lines.append(f"- **Python**: {sys.version.split()[0]}")
    lines.append("")

    # Benchmark Status
    lines.append("## Benchmark Execution Status\n")
    lines.append("| Benchmark | Type | Status | Notes |")
    lines.append("|-----------|------|--------|-------|")
    for name, result in sorted(all_results.items()):
        btype = "Python" if name in ("e2e_proof",) else "C++"
        status = result.get("status", "unknown")
        if status == "ok":
            status_str = "PASS"
        elif status == "timeout":
            status_str = "TIMEOUT"
        elif status == "failed":
            status_str = f"FAIL (exit={result.get('exit_code', '?')})"
        else:
            status_str = status.upper()
        notes = result.get("error", "")[:60]
        lines.append(f"| {name} | {btype} | {status_str} | {notes} |")
    lines.append("")

    # PRD Success Criteria
    lines.append("## PRD Success Criteria\n")
    lines.append("| Criterion | Target | Actual | Status |")
    lines.append("|-----------|--------|--------|--------|")
    for check in prd_checks:
        if check["passed"] is True:
            status = "PASS"
        elif check["passed"] is False:
            status = "FAIL"
        else:
            status = "N/A"
        lines.append(
            f"| {check['criterion']} | {check['target']} | {check['actual']} | {status} |"
        )
    lines.append("")

    # Detailed criterion notes
    lines.append("### Criterion Details\n")
    for check in prd_checks:
        lines.append(f"- **{check['criterion']}**: {check['detail']}")
    lines.append("")

    # Fragmentation Benchmark Details
    frag = all_results.get("fragmentation", {})
    frag_data = frag.get("data", {})
    if frag_data.get("scenarios"):
        lines.append("## Fragmentation Benchmark\n")
        lines.append(f"- Pool size: {frag_data.get('pool_size_mb', '?')} MB")
        lines.append(f"- Min block: {frag_data.get('min_block_size', '?')} bytes")
        lines.append(f"- Hugepage backed: {frag_data.get('hugepage_backed', '?')}\n")

        lines.append("| Scenario | Passed | Duration (ms) | Verdict |")
        lines.append("|----------|--------|--------------|---------|")
        for scenario in frag_data["scenarios"]:
            passed = "PASS" if scenario.get("passed") else "FAIL"
            lines.append(
                f"| {scenario['name']} | {passed} | "
                f"{scenario.get('duration_ms', 0):.1f} | {scenario.get('verdict', '')} |"
            )
        lines.append("")

    # TLB Pressure Benchmark Details
    tlb = all_results.get("tlb_pressure", {})
    tlb_data = tlb.get("data", {})
    if tlb_data.get("results"):
        lines.append("## TLB Pressure Benchmark\n")
        lines.append(f"- GPU memory: {tlb_data.get('gpu_total_mb', '?')} MB total, "
                      f"{tlb_data.get('gpu_free_mb', '?')} MB free")
        lines.append(f"- VMM granularity: {tlb_data.get('vmm_granularity_bytes', '?')} bytes")
        lines.append(f"- Iterations: {tlb_data.get('warmup_iters', '?')} warmup + "
                      f"{tlb_data.get('measured_iters', '?')} measured\n")

        lines.append("| Allocator | Pattern | Size | Bandwidth (GB/s) | Kernel Time (ms) |")
        lines.append("|-----------|---------|------|------------------|-----------------|")
        for r in tlb_data["results"]:
            lines.append(
                f"| {r['label']} | {r['pattern']} | "
                f"{r['size_bytes'] / (1024*1024):.0f} MB | "
                f"{r['bandwidth_gbps']:.2f} | {r['kernel_time_ms']:.3f} |"
            )
        lines.append("")

    # VMM Allocator Benchmark Details
    vmm = all_results.get("vmm_allocator", {})
    vmm_data = vmm.get("data", {})
    if vmm_data.get("vmm"):
        lines.append("## VMM Allocator Latency\n")
        lines.append("| Size | VMM p50 (ns) | VMM p99 (ns) | cudaMalloc p50 (ns) | cudaMalloc p99 (ns) | Speedup (p50) |")
        lines.append("|------|-------------|-------------|--------------------|--------------------|--------------|")
        vmm_entries = vmm_data.get("vmm", [])
        cuda_entries = vmm_data.get("cudaMalloc", [])
        for v, c in zip(vmm_entries, cuda_entries):
            speedup = c["alloc_p50_ns"] / v["alloc_p50_ns"] if v["alloc_p50_ns"] > 0 else 0
            lines.append(
                f"| {v['size'] / (1024*1024):.0f} MB | "
                f"{v['alloc_p50_ns']:.0f} | {v['alloc_p99_ns']:.0f} | "
                f"{c['alloc_p50_ns']:.0f} | {c['alloc_p99_ns']:.0f} | "
                f"{speedup:.1f}x |"
            )
        lines.append("")

    # Alloc Latency Benchmark Details
    alloc = all_results.get("alloc_latency", {})
    alloc_data = alloc.get("data", {})
    if alloc_data:
        lines.append("## Allocation Latency (Host)\n")
        lines.append(f"- Mixed TND ops/sec: {alloc_data.get('mixed_tnd_ops_per_sec', 'N/A')}")
        lines.append(f"- Mixed malloc ops/sec: {alloc_data.get('mixed_malloc_ops_per_sec', 'N/A')}")
        lines.append(f"- Speedup: {alloc_data.get('mixed_speedup', 'N/A')}x")
        lines.append(f"- Fragmentation after stress: {alloc_data.get('fragmentation_after_stress', 'N/A')}")
        lines.append("")

    # Summary
    passed_count = sum(1 for c in prd_checks if c["passed"] is True)
    failed_count = sum(1 for c in prd_checks if c["passed"] is False)
    na_count = sum(1 for c in prd_checks if c["passed"] is None)

    lines.append("## Summary\n")
    lines.append(f"- **PRD Criteria**: {passed_count} passed, {failed_count} failed, {na_count} N/A")
    lines.append(f"- **Benchmarks run**: {sum(1 for r in all_results.values() if r.get('status') == 'ok')}"
                  f" / {len(all_results)}")
    lines.append("")

    return "\n".join(lines)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="TensorNativeDriver Unified Benchmark Runner",
    )
    parser.add_argument(
        "--build-dir", type=str, default=None,
        help="Path to build directory (default: build/)",
    )
    parser.add_argument(
        "--skip-python", action="store_true",
        help="Skip Python benchmarks",
    )
    parser.add_argument(
        "--skip-cuda", action="store_true",
        help="Skip CUDA benchmarks",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show benchmark stdout/stderr",
    )
    args = parser.parse_args()

    # Resolve build directory
    if args.build_dir:
        build_dir = Path(args.build_dir).resolve()
    else:
        build_dir = PROJECT_ROOT / "build"

    if not build_dir.exists():
        print(f"Error: Build directory not found: {build_dir}")
        print("Run 'cmake .. && make' first.")
        sys.exit(1)

    print("=" * 70)
    print("  TensorNativeDriver — Unified Benchmark Suite")
    print("=" * 70)
    print(f"\n  Project root: {PROJECT_ROOT}")
    print(f"  Build dir:    {build_dir}")

    total_start = time.time()

    # Detect environment
    has_cuda = not args.skip_cuda and detect_cuda()
    has_pytorch = not args.skip_python and detect_pytorch()

    print(f"  CUDA:         {'Yes' if has_cuda else 'No'}")
    print(f"  PyTorch:      {'Yes' if has_pytorch else 'No'}")

    # Discover benchmarks
    cpp_benches, py_benches = discover_benchmarks(build_dir, has_cuda, has_pytorch)

    print(f"\n  C++ benchmarks found: {len(cpp_benches)}")
    for b in cpp_benches:
        print(f"    - {b['name']} ({'CUDA' if b['cuda'] else 'host'})")

    if not args.skip_python:
        print(f"  Python benchmarks found: {len(py_benches)}")
        for b in py_benches:
            print(f"    - {b['name']}")

    if not cpp_benches and not py_benches:
        print("\n  No benchmarks found! Build the project first.")
        sys.exit(1)

    # Create results directory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Run C++ benchmarks
    all_results: Dict[str, dict] = {}
    had_failure = False

    if cpp_benches:
        print(f"\n{'─' * 70}")
        print("  Running C++ Benchmarks")
        print(f"{'─' * 70}\n")

        for bench in cpp_benches:
            result = run_cpp_benchmark(bench, RESULTS_DIR, args.verbose)
            all_results[bench["name"]] = result
            if result["status"] not in ("ok",):
                had_failure = True

    # Run Python benchmarks
    if py_benches and not args.skip_python:
        print(f"\n{'─' * 70}")
        print("  Running Python Benchmarks")
        print(f"{'─' * 70}\n")

        for bench in py_benches:
            result = run_python_benchmark(bench, build_dir, RESULTS_DIR, args.verbose)
            all_results[bench["name"]] = result
            if result["status"] not in ("ok",):
                had_failure = True

    # Check PRD criteria
    print(f"\n{'─' * 70}")
    print("  PRD Success Criteria Check")
    print(f"{'─' * 70}\n")

    prd_checks = check_prd_criteria(all_results)

    for check in prd_checks:
        if check["passed"] is True:
            symbol = "PASS"
        elif check["passed"] is False:
            symbol = "FAIL"
        else:
            symbol = "N/A "

        print(f"  [{symbol}] {check['criterion']}")
        print(f"         Target: {check['target']} | Actual: {check['actual']}")
        print(f"         {check['detail']}")

    total_duration = time.time() - total_start

    # Generate report
    report = generate_report(all_results, prd_checks, has_cuda, has_pytorch, total_duration)
    report_path = RESULTS_DIR / "milestone1_8_results.md"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\n  Report written to: {report_path}")

    # Write aggregate JSON
    aggregate_json_path = RESULTS_DIR / "milestone1_8_aggregate.json"
    with open(aggregate_json_path, "w") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_duration_s": total_duration,
            "has_cuda": has_cuda,
            "has_pytorch": has_pytorch,
            "benchmarks": {
                name: {
                    "status": r.get("status"),
                    "data": r.get("data", {}),
                }
                for name, r in all_results.items()
            },
            "prd_criteria": prd_checks,
        }, f, indent=2, default=str)
    print(f"  JSON written to:   {aggregate_json_path}")

    # Summary
    ok_count = sum(1 for r in all_results.values() if r.get("status") == "ok")
    fail_count = len(all_results) - ok_count
    prd_passed = sum(1 for c in prd_checks if c["passed"] is True)
    prd_failed = sum(1 for c in prd_checks if c["passed"] is False)
    prd_na = sum(1 for c in prd_checks if c["passed"] is None)

    print(f"\n{'=' * 70}")
    print(f"  Benchmarks: {ok_count} ok, {fail_count} failed")
    print(f"  PRD criteria: {prd_passed} passed, {prd_failed} failed, {prd_na} N/A")
    print(f"  Total time: {total_duration:.1f}s")
    print(f"{'=' * 70}")

    return 1 if had_failure else 0


if __name__ == "__main__":
    sys.exit(main())
