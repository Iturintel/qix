# qix-doctor: check a machine before you serve

`qix-doctor` reads the machine and tells you, check by check, whether it can serve a model. Each
line is `PASS`, `WARN` or `FAIL`. A `WARN` or `FAIL` line is followed by one line that says what to
do. It starts no server, loads no model and downloads no weights.

```bash
qix-doctor                                        # the machine only
qix-doctor --model Qwen/Qwen2.5-7B-Instruct       # and whether this checkpoint fits the GPUs
qix-doctor --json                                 # the same checks as a JSON list
qix-doctor --fix                                  # install the fix where it can (today: the NVRTC row), then check again
```

The `NVRTC` row and `--fix` come with the release after 0.1.3; the `qix-doctor` of 0.1.3 has neither.

`--model` defaults to `$QIX_MODEL`. Without the installed command, run `python3 -m qix_doctor`.
Where the `qix` command is installed, `qix doctor` runs the same check with the same options.

## What it checks

| Check | PASS when | Fix it names on WARN or FAIL |
|---|---|---|
| OS and CPU | Linux on x86_64 | use a Linux x86_64 machine; a Mac or an ARM machine is refused |
| glibc | 2.28 or newer (the wheel's tag is `manylinux_2_28`) | Ubuntu 20.04+, Debian 10+, RHEL/Rocky/Alma 8+, or the container image |
| engine modules | `tnd._paged_core` loads in this Python | a pip install: `pip install --force-reinstall` the distribution that owns `tnd`; the DEB: `apt install --reinstall tensor-native-driver`; a source build: rebuild and `cmake --install` with this Python |
| NVIDIA driver | the driver answers and is at least the floor for the build's CUDA series: 570 for CUDA 12.8, 575 for 12.9, 580 for 13.0. Below that floor but at or above the CUDA minor-version compatibility floor (525.60.13 for any 12.x build, 580 for 13.x) is a `WARN`: the build should run, but no qix run on such a driver is recorded. A B200 or RTX 50-series GPU needs 570 or newer whatever the build: its architecture is new in CUDA 12.8. A B300 (and a DGX Spark GB10, 12.1) needs 575 or newer: its architecture is new in CUDA 12.9. No driver and no GPU is a `FAIL`: CPU-only hosts are not supported | install that driver branch and reboot; in a container, start it with `--gpus all` |
| GPUs | every GPU has compute capability 8.0, 8.9, 9.0, 10.0, 10.3 or 12.0 (A100, L4, L40S, H100, H200, B200, B300, RTX 50-series / RTX PRO 6000 Blackwell), and the build has code for it. Another card of compute capability 8.0 or newer that the build's code runs on (8.6: A10, A40, RTX A6000, RTX 30xx run the sm_80 code) is a `WARN`: no qix run on it is recorded | below compute capability 8.0 (T4, V100) and AMD and Apple GPUs are refused; for a build without code for the GPU, rebuild with `CUDAARCHS` including its capability or install the published wheel |
| Python | 3.10 or newer | `uv venv --python 3.12` |
| torch | exactly the release the build was linked against; a CPU-only torch (`+cpu`) is a `FAIL`: CPU-only hosts are not supported | `pip install torch==<that release>` from the matching PyTorch index |
| FlashInfer | `flashinfer-python` 0.6.13 or newer. 0.7 or later is a `WARN`: FlashInfer 0.7 is not supported yet. A release below the one qix picks for your GPU and CUDA (0.6.13 to 0.6.17 on a Blackwell GPU or under CUDA 13) is a `WARN`: `tnd-setup` upgrades it | `pip install "flashinfer-python==<release>"`, where `<release>` is the one qix picks for your GPUs and torch's CUDA (0.6.18 on a Blackwell GPU or under CUDA 13, 0.6.13 on an A100, L40S or H100 under CUDA 12), then `python -m tnd.flashinfer_toolchain prebuilt` for its prebuilt kernels (where FlashInfer publishes none for your GPU and CUDA, the hint says each op compiles at first use, which needs nvcc). With a CPU-only torch: `pip install "flashinfer-python>=0.6.13,<0.6.18"`. No `flashinfer-jit-cache`, no `flashinfer-cubin` and no nvcc is a `WARN`: the hint is `pip install "flashinfer-jit-cache==<installed release>" --no-index --find-links https://flashinfer.ai/whl/cu<NNN>/flashinfer-jit-cache/`, or a CUDA toolkit with nvcc |
| nvcc | a CUDA compiler is found (`FLASHINFER_NVCC`, `CUDA_HOME`, `CUDA_PATH`, `PATH`, `/usr/local/cuda`) | a CUDA toolkit with nvcc, or FlashInfer's prebuilt kernels (see [installation.md](installation.md)); this is a `WARN`, never a `FAIL` |
| FlashInfer kernels | the engine's own start-up check (`tnd.flashinfer_toolchain.startup_check`) says FlashInfer can load its kernels: prebuilt ones (`flashinfer-jit-cache`), ones compiled earlier, or an nvcc to compile them. `FAIL` when the server would refuse to start; the row is left out when the installed engine has no such check, or the engine modules do not load | run `python -m tnd.flashinfer_toolchain prebuilt` for the commands that install FlashInfer's prebuilt kernels, or install a CUDA toolkit with nvcc |
| NVRTC | the run-time compiler `torch` loads (NVRTC, from the `nvidia-cuda-nvrtc` wheel) can compile for every GPU; the engine's own rule (`tnd.nvrtc_toolchain`) is asked. `torch` 2.8.0 installs NVRTC 12.8, which does not know the B300 (`sm_103`). The row is left out when there is no GPU, or the engine modules do not load | `qix-doctor --fix` (it installs `nvidia-cuda-nvrtc-cu12>=12.9,<13` with `--no-deps`, checks again, and puts the old one back if that did not help), or `pip install "nvidia-cuda-nvrtc-cu12>=12.9,<13" --no-deps`; then start the server again. A `WARN`, never a `FAIL`: only a model that calls a run-time compiled `torch` op stops |
| C toolchain | a C compiler (`CC`, else `gcc`, else `clang`: Triton's own order; a plain `cc` does not count) and this Python's `Python.h` | `apt-get install g++ python3-dev`, or run qix with uv's own Python, which carries its headers. A `FAIL`: Triton builds the launcher of every kernel with them, and the server refuses to start without them (from the release after 0.1.3; 0.1.3 died on its first request) |
| C++ compiler | the two compilers FlashInfer 0.6.17 runs to build a kernel preprocess C++: nvcc's host compiler (`CC` when set, else `NVCC_CCBIN`, else `gcc`) and `CXX` (else `c++`). A `gcc` without `cc1plus` (a host with `gcc` but no `g++`) fails: there, a FlashInfer kernel that is not prebuilt fails to compile at first start with `nvcc fatal : Failed to preprocess host compiler properties`, and the server stops. With `flashinfer-jit-cache` installed, only kernels it does not hold need compiling. This row has not been run on a GPU host yet; only tests with fake compilers cover it | `apt-get install g++`; a `WARN`, never a `FAIL`: the doctor cannot tell whether prebuilt kernels cover the model |
| /dev/shm | 1 GiB or more when the machine has more than one GPU | `docker run --ipc=host` (or `--shm-size=16g`) |
| disk | 50 GiB or more free where the weights go (`HF_HUB_CACHE`, else `HF_HOME/hub`) and under `QIX_CACHE_DIR` (`WARN` below 50 GiB, `FAIL` below 5 GiB). With `--model` naming a Hub id whose weights are not yet cached, the weights' disk must also hold the weights | free space, or point the variable at a larger disk |
| model | with `--model`: the weights fit in the total GPU memory, with room for the KV cache | more or larger GPUs, or a quantized checkpoint |

The build's CUDA series, `torch` release and GPU architectures come from its `abi.json`: the wheel's
`tnd/abi.json`, else `share/tnd/abi.json` of a CMake install. A build without one (a host-only
build) is judged against CUDA 12.8, the published wheel's series, and the `torch` check cannot tell
which release it needs.

The driver floor comes from the build's runtime series (`cuda` in `abi.json`). The CUDA that
compiled the kernels (`cuda_build`, 12.9 for the published wheel) sets no floor: CUDA's minor-version
compatibility should let those kernels load on a 570 driver, but that is UNMEASURED (no run on driver
570 with the 12.9-compiled kernels is recorded), so driver 570 passes.

Below the series floor, NVIDIA's minor-version compatibility (CUDA Toolkit release notes, table
"CUDA Toolkit and Minimum Required Driver Version for CUDA Minor Version Compatibility") runs any
CUDA 12.x build on driver 525.60.13 or newer. So an A100 or L4 on a 535 or 550 driver gets a `WARN`
and the container starts. Whether qix's kernels, FlashInfer's JIT and Triton's output all run there
is UNMEASURED: no A100 or L4 run on R535 or R550 is recorded.

Whether the build has code for a GPU follows the rule the DEB's installer uses to pick a variant
(`scripts/deb/tnd-abi-activate`): an `a` image (`100a`) runs only on its own capability, an `f` image
(`100f`) on the same major with an equal or higher minor, and a plain image (`100`) the same way for
major 10 and below. So a build for `80;89;90;100` passes a B300 (10.3): two B300 runs loaded such a
build and ran its kernels.

## How it reads the machine

- **GPUs and driver:** NVML through `pynvml` when it is installed, else
  `nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version`.
- **Package versions:** from installed package metadata. The doctor never imports `torch` or
  FlashInfer, so it runs on a machine where they are missing or broken.
- **Model size:** for a local directory, `model.safetensors.index.json` (`metadata.total_size`), else
  the sum of its weight files. For a Hugging Face id, the same index file from the Hub (a few kB),
  else the file sizes the Hub lists. `HF_TOKEN` is used for gated models, as by every Hub call.

## Exit code

`0` when no check failed, `1` when at least one did. A `WARN` does not change the exit code. A script
or a container entrypoint can gate on it:

```bash
qix-doctor || { echo "fix the FAIL lines above first"; exit 1; }
```

## What it does not check

- It does not start the engine or launch a kernel, so a GPU fault or a FlashInfer kernel that fails
  at warm-up is not found here. `qix-serve --dry-run --model <id>` prints the plan the server would
  run; the first real start is the full test.
- It does not check the network: which address the server binds and what it trusts is on
  [trusted-network.md](trusted-network.md).
- The KV cache size and the batch the server picks are not estimated; `--dry-run` prints them.
