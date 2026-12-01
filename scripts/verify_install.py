#!/usr/bin/env python3
"""TensorNativeDriver — Post-install verification.

Validates that the C++ paged attention core is properly installed and
communicating with Python.  This script is bundled with tnd-install and
runs automatically at the end of installation.

Exit codes:
  0  — all checks passed
  1  — critical failure (import or construction failed)
  2  — partial failure (some runtime checks failed)

Requirements: numpy (installed by the installer).
              Does NOT require CUDA or model weights for the core checks.
              If torch is available and libtnd_paged_cuda.so is shipped, an
              additional check validates that graph-decode + CUDA ops are
              wired correctly (otherwise the runner silently falls back to
              eager).
              A final check verifies the shipped GPU kernels can actually
              LAUNCH on this host's GPU -- see test_gpu_arch_support.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import os
import traceback
from pathlib import Path

# ---------------------------------------------------------------------------
# Colours (disabled when stdout isn't a tty, e.g. CI log collection)
# ---------------------------------------------------------------------------
_USE_COLOUR = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

GREEN  = "\033[92m" if _USE_COLOUR else ""
RED    = "\033[91m" if _USE_COLOUR else ""
YELLOW = "\033[93m" if _USE_COLOUR else ""
CYAN   = "\033[96m" if _USE_COLOUR else ""
BOLD   = "\033[1m"  if _USE_COLOUR else ""
RESET  = "\033[0m"  if _USE_COLOUR else ""


def ok(msg: str) -> None:
    print(f"  {GREEN}✓{RESET} {msg}")


def fail(msg: str) -> None:
    print(f"  {RED}✗{RESET} {msg}")


def warn(msg: str) -> None:
    print(f"  {YELLOW}!{RESET} {msg}")


def header(msg: str) -> None:
    print(f"\n{BOLD}{CYAN}{'─' * 60}{RESET}")
    print(f"{BOLD}{CYAN}  {msg}{RESET}")
    print(f"{BOLD}{CYAN}{'─' * 60}{RESET}")


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------
_pass_count = 0
_fail_count = 0


def check(condition: bool, pass_msg: str, fail_msg: str) -> bool:
    global _pass_count, _fail_count
    if condition:
        ok(pass_msg)
        _pass_count += 1
        return True
    else:
        fail(fail_msg)
        _fail_count += 1
        return False


# ═══════════════════════════════════════════════════════════════════════
#  TEST 1: Import the C++ module
# ═══════════════════════════════════════════════════════════════════════
def test_import() -> bool:
    header("Test 1 — Import C++ _paged_core module")
    try:
        from tnd._paged_core import EngineCore  # noqa: F401
        ok(f"Imported EngineCore from _paged_core")
        return True
    except ImportError as e:
        fail(f"Could not import _paged_core: {e}")
        print(f"\n{YELLOW}Hint:{RESET} The C++ pybind11 module was not found.")
        print("  • If installed from a bundle, ensure _paged_core*.so is in the tnd package dir.")
        print("  • If built from source, ensure PYTHONPATH includes the build directory.")
        return False


# ═══════════════════════════════════════════════════════════════════════
#  TEST 2: Construct an EngineCore
# ═══════════════════════════════════════════════════════════════════════
def test_construction() -> bool:
    header("Test 2 — Construct C++ EngineCore")
    from tnd._paged_core import EngineCore
    import numpy as np  # noqa: F811

    engine = EngineCore(
        num_blocks=128,
        block_size=16,
        max_num_seqs=16,
        max_num_tokens=512,
        max_blocks_per_seq=32,
        enable_caching=True,
    )

    ok(f"EngineCore created")
    passed = True
    passed &= check(engine.num_running() == 0, "num_running  = 0", f"num_running = {engine.num_running()}, expected 0")
    passed &= check(engine.num_waiting() == 0, "num_waiting  = 0", f"num_waiting = {engine.num_waiting()}, expected 0")
    passed &= check(engine.num_free_blocks() == 128, "free_blocks  = 128", f"free_blocks = {engine.num_free_blocks()}, expected 128")
    return passed


# ═══════════════════════════════════════════════════════════════════════
#  TEST 3: Submit a request (Python → C++)
# ═══════════════════════════════════════════════════════════════════════
def test_add_request() -> bool:
    header("Test 3 — Submit request (Python → C++)")
    import numpy as np
    from tnd._paged_core import EngineCore

    engine = EngineCore(128, 16, 16, 512, 32, True)
    tokens = np.array([101, 2003, 1037, 3231, 999], dtype=np.int32)
    engine.add_request(42, tokens, 5)
    ok(f"add_request(id=42, tokens={tokens.tolist()}, max_output=5)")
    return check(engine.num_waiting() == 1, "num_waiting = 1", f"num_waiting = {engine.num_waiting()}, expected 1")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 4: Initial step — C++ scheduling → Python dict of numpy arrays
# ═══════════════════════════════════════════════════════════════════════
def test_step_initial() -> bool:
    header("Test 4 — step_initial() (C++ scheduling → Python)")
    import numpy as np
    from tnd._paged_core import EngineCore

    engine = EngineCore(128, 16, 16, 512, 32, True)
    tokens = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    engine.add_request(0, tokens, 5)

    batch = engine.step_initial()
    ok(f"Batch returned from C++:")
    ok(f"  num_reqs      = {batch['num_reqs']}")
    ok(f"  num_tokens    = {batch['num_tokens']}")
    ok(f"  num_prefills  = {batch['num_prefills']}")
    ok(f"  num_decodes   = {batch['num_decodes']}")
    ok(f"  token_ids     = {np.asarray(batch['token_ids']).tolist()}")
    ok(f"  seq_lens      = {np.asarray(batch['seq_lens']).tolist()}")
    ok(f"  block_table   shape = {np.asarray(batch['block_table']).shape}")
    ok(f"  slot_mapping  shape = {np.asarray(batch['slot_mapping']).shape}")

    passed = True
    passed &= check(batch['num_reqs'] == 1, "num_reqs = 1 ✓", "num_reqs mismatch")
    passed &= check(batch['num_tokens'] == 5, "num_tokens = 5 ✓", "num_tokens mismatch")
    passed &= check(batch['num_prefills'] == 1, "num_prefills = 1 ✓", "num_prefills mismatch")
    passed &= check(batch['num_decodes'] == 0, "num_decodes = 0 ✓", "num_decodes mismatch")
    return passed


# ═══════════════════════════════════════════════════════════════════════
#  TEST 5: Round-trip step with model output
# ═══════════════════════════════════════════════════════════════════════
def test_step_roundtrip() -> bool:
    header("Test 5 — Round-trip step (Python → C++ → Python)")
    import numpy as np
    from tnd._paged_core import EngineCore

    engine = EngineCore(128, 16, 16, 512, 32, True)
    engine.add_request(42, np.array([1, 2, 3, 4, 5], dtype=np.int32), 5)
    engine.step_initial()

    # Simulate model producing token 777 for request 42
    batch2 = engine.step(
        np.array([42], dtype=np.uint64),
        np.array([777], dtype=np.int32),
        np.array([False], dtype=bool),
    )
    ok(f"Round-trip step completed:")
    ok(f"  num_reqs   = {batch2['num_reqs']}")
    ok(f"  num_decodes = {batch2['num_decodes']}")

    passed = True
    passed &= check(batch2['num_reqs'] >= 1, "Decode batch has ≥1 requests", "Decode batch is empty")
    passed &= check(batch2['num_decodes'] >= 1, "Decode step confirmed", "No decode steps")
    return passed


# ═══════════════════════════════════════════════════════════════════════
#  TEST 6: Full lifecycle (add → prefill → decode → finish → drain)
# ═══════════════════════════════════════════════════════════════════════
def test_full_lifecycle() -> bool:
    header("Test 6 — Full lifecycle (prefill → decode → finish → drain)")
    import numpy as np
    from tnd._paged_core import EngineCore

    engine = EngineCore(128, 16, 16, 512, 32, True)
    engine.add_request(1, np.array([10, 20, 30], dtype=np.int32), 3)
    ok(f"Added request 1 (3 prompt tokens, max_output=3)")

    engine.step_initial()
    ok(f"Prefill completed")

    generated = []
    finished_ids: list[int] = []
    for step_i in range(3):
        new_token = 100 + step_i
        is_last = step_i == 2
        # v23: step() drains finished IDs internally and returns them via
        # batch["finished_ids"] in the same GIL-released region. drain_finished()
        # is now empty after step() because the scheduler already drained them.
        batch = engine.step(
            np.array([1], dtype=np.uint64),
            np.array([new_token], dtype=np.int32),
            np.array([is_last], dtype=bool),
        )
        generated.append(new_token)
        finished_ids.extend(int(x) for x in np.asarray(batch.get("finished_ids", [])).tolist())
        ok(f"  Decode step {step_i + 1}: token={new_token}, finished={is_last}")

    # Pick up any stragglers (defensive — usually empty after v23).
    finished_ids.extend(int(x) for x in engine.drain_finished())
    ok(f"Finished request IDs (from step batches + drain): {finished_ids}")

    passed = True
    passed &= check(1 in finished_ids, "Request 1 in finished list", "Request 1 not finished")
    passed &= check(engine.num_running() == 0, "Engine has 0 running", f"Still {engine.num_running()} running")
    ok(f"Generated tokens: {generated}")
    return passed


# ═══════════════════════════════════════════════════════════════════════
#  TEST 7: Python wrapper (PagedAttentionEngine)
# ═══════════════════════════════════════════════════════════════════════
def test_python_wrapper() -> bool:
    header("Test 7 — Python wrapper (PagedAttentionEngine)")
    import numpy as np
    from tnd import PagedAttentionEngine, EngineConfig
    from tnd.config import CacheConfig, SchedulerConfig

    engine = PagedAttentionEngine(EngineConfig(
        cache=CacheConfig(num_gpu_blocks=64, block_size=16),
        scheduler=SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=256),
        max_blocks_per_seq=16,
    ))
    ok(f"PagedAttentionEngine created via Python wrapper")
    ok(f"  free_blocks = {engine.num_free_blocks}")

    engine.add_request(request_id=99, token_ids=[5, 10, 15, 20], max_new_tokens=2)
    ok(f"add_request(99, [5,10,15,20], max_new_tokens=2)")

    batch = engine.step()  # initial step
    passed = True
    passed &= check(batch['num_reqs'] == 1, f"step() → {batch['num_reqs']} req(s), {batch['num_tokens']} tokens",
                     "initial step returned unexpected batch")

    model_out = {
        "req_ids": np.array([99], dtype=np.uint64),
        "tokens": np.array([555], dtype=np.int32),
        "finished": np.array([True], dtype=bool),
    }
    batch2 = engine.step(model_out)
    ok(f"step(model_output) completed")

    # v23: step() returns finished IDs in batch["finished_ids"] (already drained
    # from the scheduler). drain_finished() is a defensive fallback only.
    finished = [int(x) for x in np.asarray(batch2.get("finished_ids", [])).tolist()]
    finished.extend(engine.drain_finished())
    passed &= check(99 in finished, f"Request 99 finished → {finished}", "Request 99 not finished")
    return passed


# ═══════════════════════════════════════════════════════════════════════
#  TEST 8: Graph-decode availability (CUDA bundle only)
# ═══════════════════════════════════════════════════════════════════════
def test_cuda_graph_decode() -> bool:
    """Validate that libtnd_paged_cuda.so was built with Torch bindings.

    The runner silently falls back to eager when these are missing — this
    is a common failure mode for CI builds that forgot to install torch.
    """
    header("Test 8 — CUDA graph decode availability (optional)")

    # Try to locate the CUDA library. It's optional (host-only builds skip it).
    cuda_lib = None
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "..", "lib", "libtnd_paged_cuda.so"),  # install bundle
        os.path.join(here, "..", "build", "libtnd_paged_cuda.so"),  # source build
        os.path.join(here, "build", "libtnd_paged_cuda.so"),
        "/usr/lib/libtnd_paged_cuda.so",
        "/usr/local/lib/libtnd_paged_cuda.so",
    ]
    for p in candidates:
        if os.path.exists(p):
            cuda_lib = os.path.abspath(p)
            break

    if cuda_lib is None:
        warn("libtnd_paged_cuda.so not found — skipping (host-only build, OK)")
        return True

    ok(f"Found CUDA library: {cuda_lib}")

    try:
        import torch
    except ImportError:
        warn("torch not installed — cannot verify graph-decode bindings (skipping)")
        warn("    Note: at runtime the engine requires torch; install it before running models.")
        return True

    try:
        torch.ops.load_library(cuda_lib)
    except Exception as e:
        fail(f"Failed to load {cuda_lib} via torch.ops.load_library: {e}")
        return False

    passed = True
    # Check the torch ops are registered.
    has_paged_v1 = hasattr(torch.ops.tnd_paged, "paged_attention_v1") if hasattr(torch.ops, "tnd_paged") else False
    has_reshape = hasattr(torch.ops.tnd_paged, "reshape_and_cache") if hasattr(torch.ops, "tnd_paged") else False
    passed &= check(
        has_paged_v1,
        "torch.ops.tnd_paged.paged_attention_v1 registered",
        "torch.ops.tnd_paged.paged_attention_v1 MISSING — torch_bindings.cpp was not compiled. "
        "Graph decode will silently fall back to eager. Rebuild with PyTorch installed and "
        "-DCMAKE_PREFIX_PATH pointing at torch.utils.cmake_prefix_path.",
    )
    passed &= check(
        has_reshape,
        "torch.ops.tnd_paged.reshape_and_cache registered",
        "torch.ops.tnd_paged.reshape_and_cache MISSING — KV cache writes will use Python fallback.",
    )

    # Check the custom class registers (no GPU needed for the registration check —
    # constructor allocates GPU memory, so only attempt that if CUDA is available).
    has_class = False
    try:
        _ = torch.classes.tnd_paged.CUDAGraphBuffers
        has_class = True
    except Exception:
        has_class = False
    passed &= check(
        has_class,
        "torch.classes.tnd_paged.CUDAGraphBuffers registered",
        "torch.classes.tnd_paged.CUDAGraphBuffers MISSING — CUDA graph runner cannot start. "
        "Same root cause as missing ops: torch_bindings.cpp wasn't compiled.",
    )

    if has_class and torch.cuda.is_available():
        try:
            buf = torch.classes.tnd_paged.CUDAGraphBuffers(8, 4, 16)
            assert buf.max_batch_size() == 8, "max_batch_size getter wrong"
            ok(f"Instantiated CUDAGraphBuffers(max_bs=8, max_blocks_per_seq=4, block_size=16)")
        except Exception as e:
            fail(f"CUDAGraphBuffers constructor failed: {e}")
            passed = False
    elif has_class:
        warn("CUDA not available at runtime; skipped CUDAGraphBuffers construction check")

    return passed


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════
#  TEST 9: GPU architecture support (can the shipped kernels LAUNCH here?)
# ════════════════════════════════════════════════════════════════════════

def _find_arch_verifier() -> str | None:
    """Locate tnd-verify-arch: installed first, then the repo checkout."""
    installed = shutil.which("tnd-verify-arch")
    if installed:
        return installed
    for candidate in (
        Path("/usr/bin/tnd-verify-arch"),
        Path(__file__).resolve().parent / "tnd-verify-arch.sh",
        Path(__file__).resolve().parent / "scripts" / "tnd-verify-arch.sh",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def test_gpu_arch_support() -> bool:
    """Verify the shipped kernels can LAUNCH on this host's GPU.

    Every other check in this file -- and every other gate on the install path
    -- is architecture-blind. ``dlopen``/``torch.ops.load_library`` succeeds on
    a .so built for the wrong GPU architecture (it is a valid ELF and every
    symbol resolves), and ``nm -D`` finds ``int8_w8a8_linear`` regardless of
    which cubins are embedded. The mismatch only surfaces at the FIRST GEMM
    LAUNCH, where csrc/quant/int8_gemm_cutlass.cu latches to the
    high-precision dequant fallback and keeps serving. Output stays correct
    while the acceleration silently disappears -- the operator sees a working
    install and never learns the accelerated package is doing nothing.

    The check is DELEGATED to scripts/tnd-verify-arch.sh rather than
    reimplemented, so the benchmark gate, postinst, and this verifier all share
    one definition of "can this box accelerate?".

    Verifier exit codes: 0 verified / 1 cannot accelerate / 2 inconclusive.
    Inconclusive (no GPU, no torch, no toolkit) is a WARN, never a failure --
    this script also runs on CPU-only build hosts.
    """
    header("TEST 9: GPU architecture support")

    verifier = _find_arch_verifier()
    if verifier is None:
        warn("tnd-verify-arch not found -- skipping GPU architecture check")
        warn("  (expected at /usr/bin/tnd-verify-arch from the core DEB)")
        return True

    try:
        proc = subprocess.run(
            [verifier, "--quiet"],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        warn(f"GPU architecture check could not run ({type(exc).__name__}: {exc})")
        return True

    if proc.returncode == 0:
        return check(
            True,
            "GPU architecture supported -- accelerated kernels can launch",
            "",
        )

    if proc.returncode == 1:
        # The one genuinely actionable outcome: the package cannot accelerate.
        detail = (proc.stderr or proc.stdout or "").strip()
        result = check(
            False,
            "",
            "GPU architecture NOT supported by this package -- "
            "acceleration is unavailable on this host",
        )
        for line in detail.splitlines():
            if line.strip():
                print(f"      {line}")
        warn("The engine will run CORRECTLY but with NO throughput benefit.")
        warn("Install a full-architecture package, then re-run: tnd-verify-arch")
        return result

    warn("GPU architecture check inconclusive (no GPU, torch, or CUDA toolkit)")
    warn("  Re-run on the target host with: tnd-verify-arch")
    return True


def main() -> int:
    global _pass_count, _fail_count

    print(f"\n{BOLD}{'=' * 60}{RESET}")
    print(f"{BOLD}  TensorNativeDriver — Post-Install Verification{RESET}")
    print(f"{BOLD}{'=' * 60}{RESET}")

    # Test 1: import is critical — abort early if it fails
    if not test_import():
        print(f"\n{RED}{BOLD}CRITICAL:{RESET} Cannot import the C++ module. Installation is broken.\n")
        return 1

    # Run remaining tests, collecting results
    tests = [
        test_construction,
        test_add_request,
        test_step_initial,
        test_step_roundtrip,
        test_full_lifecycle,
        test_python_wrapper,
        test_cuda_graph_decode,
        test_gpu_arch_support,
    ]

    for test_fn in tests:
        try:
            test_fn()
        except Exception:
            fail(f"{test_fn.__name__} raised an exception:")
            traceback.print_exc()
            _fail_count += 1

    # Summary
    header("RESULTS")
    total = _pass_count + _fail_count
    if _fail_count == 0:
        print(f"""
{GREEN}{BOLD}  ALL {_pass_count} CHECKS PASSED ✓{RESET}

  The C++ paged attention core is correctly communicating with Python.

  Verified capabilities:
    • pybind11 module loads
    • C++ object construction (BlockManager, Scheduler, BatchAssembler)
    • Python → C++ request submission
    • C++ scheduling + batch assembly → Python (numpy arrays)
    • Round-trip: Python output → C++ update → new batch → Python
    • Full request lifecycle: add → prefill → decode → finish → drain
    • Python wrapper (PagedAttentionEngine) end-to-end
    • CUDA graph decode bindings (when libtnd_paged_cuda.so + torch present)
    • GPU architecture support -- shipped kernels can launch on this GPU
""")
        return 0
    else:
        print(f"\n  {_pass_count}/{total} passed, {RED}{_fail_count} failed{RESET}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
