# Installation

Every way to get qix onto a machine. Each one needs an NVIDIA GPU and its driver; FlashInfer's kernels need
a CUDA toolkit with nvcc, or FlashInfer's prebuilt kernels (the "Machine" row under [Install the wheel](#install-the-wheel)).

| Channel | What you run | What you get | Page |
|---|---|---|---|
| Wheel | `uv pip install` or `pip install` | the `tnd` package and `qix-serve` in your own Python environment. This is the way to use qix. No CUDA toolkit is needed to serve once FlashInfer's prebuilt kernels are installed next to it ([Serving with the driver only](#serving-with-the-driver-only)); without them, FlashInfer compiles its attention kernels with `nvcc` at the first start | [below](#install-the-wheel) |
| Linux packages | `apt install` or `dnf install` of the release files | `/opt/qix` with its own Python, torch and CUDA libraries, FlashInfer's prebuilt kernels, and a `qix` systemd service. The files are attached to the GitHub release from v0.1.3 | [linux-packages.md](linux-packages.md) |
| Install script | one shell command | `~/.local/share/qix` as a user, or `/opt/qix` as root, with FlashInfer's prebuilt kernels, plus an optional systemd service as root (`--service`). Served from the `main` branch | [install-script.md](install-script.md) |
| Container image | `docker run` | qix in an image, caches in `/cache/qix`. Public: `ghcr.io/iturintel/qix:0.1.3-cu12`, linux/amd64 only | [container.md](container.md) |
| Kubernetes | a Helm chart, or one manifest | qix pods on one GPU node, caches on a volume at `/cache`. Runs the container image. The Helm chart is not in a chart repository: install it from a copy of the repository | [kubernetes.md](kubernetes.md) |
| Cloud images and recipes | a VM image, or a recipe per cloud | a GPU VM with qix installed. Both run the container image. One Google Cloud image is public; no AWS or Azure image is built. No recipe has been run on a GPU yet | [cloud-images.md](cloud-images.md), [cloud-recipes.md](cloud-recipes.md) |
| Build from source | CMake, or `pip install .` | a build you can change, or one against another `torch` | [build-from-source.md](build-from-source.md) |

What is published today, checked 2026-12-16:

- The wheel on PyPI: `iturai-qix` 0.1.3, the newest, for Python 3.10, 3.11, 3.12 and 3.13. 0.1.0 and 0.1.2 have
  Python 3.10 and 3.12 only.
- The install script.
- The `.deb` and `.rpm` packages, on the GitHub release from v0.1.3.
- The container image `ghcr.io/iturintel/qix`, tags `0.1.3-cu12` and `latest`. Both hold release 0.1.3 from the
  same commit, but they are different builds: `latest` was built on 2026-12-08 and `0.1.3-cu12` on 2026-12-10.
- One Google Cloud machine image, in family `qix` of project `iturai-qix-images`
  ([cloud-images.md](cloud-images.md)).

Not published: the Helm chart in a chart repository, and AWS or Azure machine images. The cloud recipes have not
been run on a GPU yet.

A source build installs in one of two ways:

| Way | What you get | What you do not get |
|---|---|---|
| The CMake build, then `cmake --install` ([build-from-source.md](build-from-source.md)) | the `tnd` Python package and its compiled modules, the `qix-serve` launcher, `tnd-node-router`, the serving profiles, the shared libraries | the parts that are not in the open tree (the last table on this page) |
| `pip install .` from the repository root | the `tnd` Python package and its compiled modules, `qix-serve`, `tnd-node-router`, `tnd-serve-launch` and the serving profiles, built by CMake under `setup.py` | the shared libraries under `<prefix>/lib`, the C++ headers and the `tnd-enable` tools |

This page lists what the machine needs first, and what each way puts where.

On Linux x86_64 with an NVIDIA GPU, [install-script.md](install-script.md) does the wheel install in one
command: it brings its own `uv` and Python 3.12 and can add a systemd service.

## Install the wheel

The wheel is named `iturai-qix`; the Python import name is `tnd`. It holds what a served model
needs: the `tnd` package and its compiled modules, the CUDA library, `qix-serve`,
`tnd-node-router`, `tnd-serve-launch` and the serving profiles.

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install iturai-qix
qix-serve --dry-run --model Qwen/Qwen2.5-7B-Instruct     # prints the plan, starts nothing
qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

`pip install iturai-qix` works the same way. You do not have to activate
the environment: `.venv/bin/tnd-serve` starts the server with that environment's Python.

PyPI has wheels for Python 3.10 to 3.13 from release 0.1.3 (0.1.0 and 0.1.2 have 3.10 and 3.12 only). On
another Python, or with 0.1.0 or 0.1.2 pinned on 3.11 or 3.13, the installer finds no wheel and falls back to the
source package, a CUDA build that needs a CUDA toolkit (not tested).

**The release after 0.1.3 installs FlashInfer's prebuilt kernels itself.** When `qix-serve` starts in an
environment with no `flashinfer-jit-cache`, and the machine has no `nvcc` or no working C++ compiler, it installs the
prebuilt kernels into that environment before FlashInfer loads (`tnd.flashinfer_toolchain.fetch_prebuilt`). It runs
the commands `python -m tnd.flashinfer_toolchain prebuilt` prints, so it downloads from https://flashinfer.ai. It also
replaces a `flashinfer-jit-cache` whose version is not the installed `flashinfer-python`'s (FlashInfer refuses that
pair). It does nothing when `TND_DISABLE_FLASHINFER=1` or `nvidia-smi` lists no GPU. Several ranks of one start share
one install, and when it fails the other ranks of that start do not retry it; a restart tries again. The install
may move `flashinfer-python` to the release FlashInfer publishes kernels for (0.6.18 on Blackwell or CUDA 13). `QIX_PREBUILT_KERNELS=0` turns it off.
With the kernels in place, a `pip` or `uvx` start needs neither `nvcc` nor `g++`, only a C compiler and this Python's
headers for Triton (`gcc` and `python3-dev` on Debian and Ubuntu; uv's own Pythons carry their headers). A failed
download is logged, and the start then refuses or fails as below. Run once on an L4 with nvcc and no `g++`: the first install took 38 s (0.4 s from uv's cache), chat answered, and a restart installed nothing.

**On 0.1.3, install `g++` first.** Without FlashInfer's prebuilt kernels, FlashInfer compiles its kernels with `nvcc` at the
first start, and `nvcc` needs the host C++ compiler. A machine with `gcc` but no `g++` stops at warm-up:

```text
gcc: fatal error: cannot execute ‘cc1plus’: execvp: No such file or directory
nvcc fatal   : Failed to preprocess host compiler properties.
```

The `qix-doctor` of 0.1.3 does not catch this: it printed `PASS C toolchain /usr/bin/gcc and Python.h` on the same
machine. The release after 0.1.3 adds a `C++ compiler` row that warns ([doctor.md](doctor.md)). The fix is `apt-get install g++ python3-dev` on Debian and Ubuntu. Seen on 2026-12-16 on a Google Cloud Deep Learning VM
image (`common-cu129-ubuntu-2404-nvidia-580`), which has `nvcc` and `gcc` but no `g++`. After `apt-get install g++`,
the `uvx` command below answered 94 s after start.

### One line with `uvx`

`uvx` runs a command from a package without a project or an environment to manage. It creates a
cached environment with the Python you name, installs the wheel and its dependencies there, and
runs the command:

```bash
uvx --python 3.12 --from iturai-qix qix-serve --model Qwen/Qwen2.5-7B-Instruct
```

`--python` takes 3.10 to 3.13, the versions 0.1.3 has wheels for; uv downloads that Python if the machine lacks it. The
second run reuses the cached environment and skips the install. The machine still needs what the
table below lists: a CUDA toolkit with `nvcc` and `g++` (see "On 0.1.3, install `g++` first" above), or
FlashInfer's prebuilt kernels (the "Machine" row). The release after 0.1.3 installs those kernels into the cached
environment at the first start, as described above.

**A wheel you built yourself.** To install your own build instead of the PyPI release, put the
wheel files in a folder and point the installer at it: `uv pip install iturai-qix --find-links ./wheels/`.
The files are named like `iturai_qix-<version>-cp312-cp312-manylinux_2_28_x86_64.whl`. The
installer reads the version and the Python tag from each file name, takes the files that fit your
Python, and installs the newest. To install one exact build, give its file instead:
`uv pip install ./wheels/<that file>`. Build the wheel on a machine with a CUDA toolkit.
[Build from source](build-from-source.md) has the full commands; in short:

```bash
python3 -m venv .build-venv && source .build-venv/bin/activate
pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
pip install "cmake>=3.24,<4" ninja "pybind11>=2.12" "setuptools>=69" wheel numpy
CMAKE_ARGS="-DTND_ENABLE_FP8_GEMM=ON" pip wheel . --no-deps --no-build-isolation -w wheels/
```

`CMAKE_ARGS="-DTND_ENABLE_FP8_GEMM=ON"` builds the gpt-oss expert kernel for H100 and H200, as the
released wheel does ([build-from-source.md](build-from-source.md#build-a-wheel-with-pip-cmake_args)).

The two pairs we built and served with:

| CUDA toolkit | `torch` | Where |
|---|---|---|
| 12.9 | 2.8.0 (the `cu128` index) | an AlmaLinux 8 container with GCC 12; 19 min 23 s for the Python 3.10 and 3.12 wheels on 8 cores, with five GPU architectures |
| 13.0 | 2.11.0 (the `cu130` index) | Ubuntu 24.04 with GCC 13; 5 min 16 s for one wheel on 12 cores, with seven GPU architectures |

CUDA toolkit 13.2 does not compile `csrc/models/v4_decode_topk.cu`. A wheel built on your own
machine is tagged `linux_x86_64`, not `manylinux_2_28_x86_64`: it installs on the same Linux
release or a newer one. ["What `pip install .` builds"](#what-pip-install-builds) lists what
goes into the wheel.

What the wheel needs and brings:

| | |
|---|---|
| Machine | Linux on x86_64 with glibc 2.28 or newer (the wheel's tag is `manylinux_2_28_x86_64`), an NVIDIA GPU, its driver, a C and C++ compiler and the Python headers (Triton builds a small C launcher with them; FlashInfer compiles C++). A CUDA toolkit with `nvcc`, or FlashInfer's prebuilt kernels: `flashinfer-jit-cache` at the installed `flashinfer-python` version, from https://flashinfer.ai/whl/cu128 (the Linux packages install it; see [Serving with the driver only](#serving-with-the-driver-only)). The wheel keeps `flashinfer-python` below 0.6.18, the newest release with prebuilt cu128 kernels (0.6.17 on 2026-12-03), so pip installs 0.6.17. On a machine without nvcc, add the kernels: `uv pip install "flashinfer-jit-cache==0.6.17" --no-index --find-links https://flashinfer.ai/whl/cu128/flashinfer-jit-cache/`. FlashInfer 0.7 is not supported yet: PyPI `iturai-qix` 0.1.2 and 0.1.3 have the cap, but 0.1.0 has none and installs 0.7, so with 0.1.0 pin `"flashinfer-python>=0.6.13,<0.6.18"` beside it, or install 0.1.3 |
| Python | 3.10 to 3.13 for 0.1.3, one wheel file each; 3.10 or 3.12 for 0.1.0 and 0.1.2. Not 3.14: `torch` 2.8.0 has no 3.14 wheel |
| `torch` | `2.8.0`, installed with the wheel. The CUDA library in the wheel loads only against the `torch` release it was built with |
| Other packages installed with it | `flashinfer-python`, `transformers`, `huggingface_hub`, `safetensors`, `numpy` |
| GPUs it has code for | compute capability 8.0, 8.9, 9.0, 10.0 and 10.3: A100, L4, L40S, H100 and H200, B200, B300 |
| Size | 22.5 MB per wheel for 0.1.0; later wheels also carry the FP8 and gpt-oss Hopper kernels and are larger |

If another `torch` is installed over the wheel's, `tnd` stops at import and names both versions
and the fix (`pip install torch==2.8.0`). It does not fall back to a slower path.

What was run, and what was not:

- One B200, Ubuntu 24.04, Python 3.12, 2026-12-01: the install took 16 s with its dependencies,
  and `qix-serve --model Qwen/Qwen2.5-7B-Instruct` answered its first request 142 s after start.
- One B300, Ubuntu 24.04, Python 3.12, release 0.1.2 from PyPI, 2026-12-07: the install took 33 s
  with its dependencies, the server was ready 150 s after start, and it answered 64 of 64 requests.
- The release workflow builds the 3.11 and 3.13 wheels with the same recipe as 3.10 and 3.12; 0.1.3 is the first release that has them. For
  each of 3.10 to 3.13, the wheel's dependencies (`torch` 2.8.0, `flashinfer-python`,
  `transformers` and the rest) resolve on Linux x86_64 (`uv pip compile`, 2026-12-03). No 3.11 or
  3.13 wheel has been installed on a GPU yet.
- That machine had a CUDA toolkit installed. FlashInfer compiled its kernels with it at the first
  start. A machine with the driver only and the prebuilt kernels has not been tested on a GPU yet.
- One L4 (Google Cloud g2-standard-8), Ubuntu 24.04, release 0.1.3, `Qwen/Qwen2.5-0.5B-Instruct`, 2026-12-16:
  `uvx --python 3.12 --from iturai-qix qix-serve --model <model>` with no prebuilt kernels failed at warm-up with
  the `cc1plus` error above. After `apt-get install g++` the same command answered 94 s after start.
- No other GPU, no multi-GPU layout and no DeepSeek-V4 model has been served from the wheel. The
  Python 3.10 wheel was built and never installed.

## Serving with the driver only

FlashInfer, the attention library the wheel installs, compiles each kernel with `nvcc` the first
time it is used, unless a compiled copy is installed. FlashInfer publishes those copies in two
packages:

| Package | What it holds | Where it is published |
|---|---|---|
| `flashinfer-jit-cache` | The compiled kernels, one build per CUDA version (`+cu128`, `+cu129`, `+cu130`). Version 0.6.13+cu128 holds 562: batch decode and prefill for head sizes 64, 128 and 256 with fp16, bf16 and fp8 KV cache, MLA, sampling, norm, rope, the MoE and GEMM families | FlashInfer's own index, `https://flashinfer.ai/whl/cu<NNN>/`. Not on PyPI, so the wheel cannot depend on it |
| `flashinfer-cubin` | Precompiled TensorRT-LLM kernel files. Without it FlashInfer downloads them at first use, which needs network, not a compiler | PyPI. 0.6.13 is its newest release |

The wheel installs `flashinfer-python` 0.6.17. With its `torch` 2.8.0 (CUDA 12.8), add the kernels of the same
version to the same environment:

```bash
uv pip install "flashinfer-python==0.6.17"
uv pip install "flashinfer-jit-cache==0.6.17" --no-index \
    --find-links https://flashinfer.ai/whl/cu128/flashinfer-jit-cache/
```

In a venv made with `python -m venv`, write `pip install` for `uv pip install`. `flashinfer-cubin` is left out:
its newest release is 0.6.13, FlashInfer refuses a cubin of another version, and without it FlashInfer downloads
those files at first use. On two B200s with release 0.1.3 (2026-12-10) the second line cut a first start from
107 s to 83 s and FlashInfer compiled nothing; that machine also had `nvcc`.

`flashinfer-jit-cache` must carry the same version as `flashinfer-python`; FlashInfer refuses to
start otherwise. On a B300 (compute capability 10.3) take the `cu129` index instead: its build has
code for 10.3 and the `cu128` build does not. To get the lines for your own machine, run:

```bash
python -m tnd.flashinfer_toolchain prebuilt
```

It prints what it found (an `nvcc`, the prebuilt kernels, kernels compiled earlier) and the
install commands for the installed `torch` and the visible GPUs. In a venv with no `pip` (what
`uv venv` makes) the commands are `uv pip install --python <this python>`.

What the server does at start, before FlashInfer loads, for a model that uses it. A model that never
loads FlashInfer (a head size FlashInfer is not routed for, or `TND_DISABLE_FLASHINFER=1`) skips this
check and serves on qix's own attention kernel:

| `nvcc` | `flashinfer-jit-cache` | What happens |
|---|---|---|
| found | any | Starts. FlashInfer compiles a kernel that is not prebuilt, once, and caches it under the qix cache directory (`$QIX_CACHE_DIR/flashinfer`, by default `~/.cache/qix/flashinfer`; [configuration.md](configuration.md)) |
| none | installed | Starts. A kernel outside the prebuilt set (another head size, say) stops the server when first used, with an error that names the kernel and the fix. A feature that probes its kernel first (fp8 KV cache, paged prefill) is turned off instead, and the log line names the kernel |
| none | not installed, but kernels compiled earlier on this machine by the same `flashinfer-python` version | Starts with a warning and loads those kernels. Any other kernel fails by name when first used, or turns its feature off as above |
| none | not installed, nothing compiled | From the release after 0.1.3: installs the prebuilt kernels first (`QIX_PREBUILT_KERNELS=0` turns that off), then starts. When that install fails, or on 0.1.3: refuses to start. The error names the missing package and prints the install commands. `TND_FLASHINFER_JIT_CHECK=warn` starts it anyway |
| found, but no working C++ compiler (`gcc` without `g++`) | not installed | From the release after 0.1.3: installs the prebuilt kernels first, then starts. On 0.1.3: the first kernel FlashInfer compiles fails with the `cc1plus` error |

Other run-time compilers on the serving path:

- **Triton** compiles its kernels with `ptxas`, NVIDIA's assembler. The `ptxas` inside Triton 3.4.0
  (the one `torch` 2.8.0 installs) is from CUDA 12.8 and does not know the B300. So the wheel also
  installs `nvidia-cuda-nvcc-cu12` 12.9, and the engine points Triton at its `ptxas`. This starts
  with `iturai-qix` 0.1.2: on a B300, 0.1.0 stops at start-up with
  `ptxas fatal : Value 'sm_103a' is not defined for option 'gpu-name'`. Triton also builds a small
  C launcher with the host C compiler and `Python.h` the first time it runs. FlashInfer compiles C++, and with `gcc` alone it
  stops with a `cc1plus` error. Install `g++`, which brings `gcc` with it, and the Python headers
  (`apt-get install g++ python3-dev` on Debian and Ubuntu). uv's own Pythons carry their headers;
  a venv made from the distribution's `/usr/bin/python3` does not until `python3-dev` is installed.
  Without the compiler or the headers, 0.1.3 dies on its first request
  (`Python.h: No such file or directory`, seen on a GCP L4 on 2026-12-17). From the release after
  0.1.3 the server refuses to start instead, and names the fix; `TND_TRITON_LAUNCHER_CHECK=warn`
  starts it anyway.
- **torch** compiles a few element-wise ops with NVRTC, a library that comes with `torch` itself.
  It needs no toolkit. The NVRTC that `torch` 2.8.0 installs is from CUDA 12.8 and does not know the B300
  (`sm_103`), and `torch` pins it exactly, so the wheel cannot require a newer one. On a B300, a model that
  calls one of these ops (`exp2`, `erfc`, `lgamma`, `prod`, `special.*`) stops. `qix-doctor` warns
  about it (the `NVRTC` row), and `qix-doctor --fix` installs one that knows the B300. Both come with the
  release after 0.1.3: the `qix-doctor` of 0.1.3 has no `NVRTC` row and no `--fix`, and passes a B300 that has
  the fault. By hand, on any release: `pip install "nvidia-cuda-nvrtc-cu12>=12.9,<13" --no-deps`.

Verified on 2026-12-16 on one L4 with release 0.1.3: the install script put `flashinfer-jit-cache` 0.6.17+cu128
next to the wheel, and the server answered 63 s after start. That machine also had `nvcc`.

Not verified: no GPU machine without a CUDA toolkit has served from the wheel yet. The kernel list
above was read from the `flashinfer-jit-cache` 0.6.13+cu128 wheel's file list, and the start-up
check is tested with mocks only. Loading a kernel compiled earlier without `nvcc` was run against
the real `flashinfer-python` 0.6.13 `JitSpec` on a CPU machine, not on a GPU.

## System requirements

| Need | Version | Where it is stated |
|---|---|---|
| OS | Linux, x86_64 | The packaged build targets Linux on x86_64. No file in the open tree checks the platform. |
| CMake | 3.22.1 or newer for the CMake build; 3.24 or newer and below 4 for `pip install .` | `CMakeLists.txt:1` (`cmake_minimum_required`); `pyproject.toml:9` |
| C++ compiler | C++17 | `CMakeLists.txt:4` (`CMAKE_CXX_STANDARD 17`) |
| Python | 3.10 or newer | `pyproject.toml` (`requires-python = ">=3.10"`). No file in the open tree sets an upper bound. Releases build wheels for 3.10 to 3.13 (the `classifiers` in `pyproject.toml`); 0.1.3 has all four, 0.1.0 and 0.1.2 have 3.10 and 3.12 only; a source build on a newer Python needs a `torch` that supports it. |
| Rust (`cargo`) | any recent stable toolchain | `CMakeLists.txt` builds tokenizers-cpp, which compiles its Rust code with `cargo`. Needed for a build from source only; the wheel carries the built library. |
| pybind11 | any version CMake finds through `python -m pybind11 --cmakedir`; 2.12 or newer for `pip install .` | `CMakeLists.txt:1495-1509`; `pyproject.toml:11`. Without it the Python bindings and the HTTP server are not built. |
| CUDA toolkit | optional; see below | `CMakeLists.txt:81-121` |
| PyTorch | required when CUDA is on | `TND_REQUIRE_TORCH` (`CMakeLists.txt:16`) fails the configure when CUDA is enabled and torch is missing |

The first configure downloads its C++ dependencies with CMake `FetchContent` (abseil-cpp, xxHash,
tokenizers-cpp, cpp-httplib, nlohmann/json, minja, xgrammar, GoogleTest and, with CUDA, CUTLASS and
FlashInfer), so it needs network access.

### CUDA versions

CMake does not refuse any CUDA version. What a build contains depends on the version it finds:

| CUDA toolkit | Effect | Where |
|---|---|---|
| none, or neither `libcuda.so.1` nor the toolkit's stub `libcuda` (`lib64/stubs`, `CMakeLists.txt:98-102`) | host-only build: the scheduler, block manager and batch assembler, no GPU kernels | `CMakeLists.txt:104-120` |
| below 11.8 | FP8 KV-cache and FP8 GEMM kernels are turned off | `CMakeLists.txt:133`, `:151` |
| 12.0 or newer | the sm_90 FP8 GEMM can build | `CMakeLists.txt:181` |
| 12.8 or newer | sm_100 (B200, GB200) is added to the default architecture list | `cmake/TndPackagingContracts.cmake:38-39` |
| 12.9 or newer | sm_103 (B300, GB300) is added as well | `cmake/TndPackagingContracts.cmake:36-37` |
| 13.0 or newer | sm_70 is dropped from the default list; CUTLASS v4.5.0 is used | `cmake/TndPackagingContracts.cmake:26-30`, `CMakeLists.txt:193-196` |

The full architecture rule is on [build-from-source.md](build-from-source.md).

### Python packages

The serving path imports these at run time:

- `torch` (a CUDA build that matches the toolkit you build against)
- `flashinfer`
- `transformers`, `safetensors`, `huggingface_hub`
- `numpy`
- `pyyaml` (read only when a sampling profile is requested)

`pip install .` installs `numpy`, `torch`, `transformers`, `huggingface_hub` and `safetensors`
(`setup.py`, `dependencies`). What it asks of `torch` depends on the build:

- A host-only build takes any `torch`.
- A CUDA build requires the exact `torch` release it was compiled with, and `flashinfer-python`.
  The CUDA library in the wheel loads only against that release. `import tnd.sampler` stops with
  an ImportError that names both versions if another one is installed later.

Install a `torch` built for the CUDA version you compile with, before you
configure: CMake reads torch's C++ ABI setting from that interpreter
(`cmake/TndPackagingContracts.cmake`, `tnd_probe_torch_cxx11_abi`).

## What `pip install .` builds

`pyproject.toml` names the distribution `iturai-qix`; the import name is `tnd`. It has no licence
field yet (`pyproject.toml`). `setup.py` runs CMake, builds named targets and copies the
results into the wheel's `tnd/` package (`setup.py:158-229`):

| In the wheel | When |
|---|---|
| the `tnd` package and every `tnd.*` package under `python/`, except `tnd.harness` | always (`setup.py:46`, `setup.py:64-68`) |
| `tnd/_paged_core` (the engine module) and `tnd/libtnd_paged_core.so` | always |
| `tnd/_tnd_server` (the HTTP server module) and `tnd/libtnd_server.so` | when CMake finds pybind11 |
| `tnd/_paged_cuda` | when `nvcc` is found through `CUDACXX`, `CUDA_HOME` or `PATH` (`setup.py:113-122`); otherwise the build is host-only |
| `tnd/libtnd_paged_cuda.so` (the CUDA library the sampler and the DeepSeek-V4 kernels load) and `tnd/abi.json` (the `torch` and CUDA it was built with) | when `nvcc` is found |
| `tnd/sampling_profiles.yaml`, the Triton config files under `tnd/kernels/configs/` | always (`setup.py:56-59`) |
| `qix-serve`, `tnd-node-router`, `tnd-serve-launch`, in the environment's `bin` | always |
| `qix-doctor`, in the environment's `bin` (a console script that runs `qix_doctor`) | always |
| the serving profiles, in `<environment>/share/tnd/serving-profiles` | always |

`qix-serve` finds the profiles beside itself: it reads `<its directory>/../share/tnd/serving-profiles`
first. The wheel's version comes from the nearest `v0.*` git tag: `0.1.0` on the tag, `0.1.1.dev7` seven commits
past it, and `0.1.0.dev<commit count>` when there is none. It never carries a `+<sha>` label.

A build with a CUDA toolkit needs `torch` in the Python that runs the build, so pass
`--no-build-isolation`: `pip install --no-build-isolation .`

A wheel built this way requires the exact `torch` release of the Python that built it, not the
`2.8.0` of the published wheel.

## What `make install` puts where

After the build on [build-from-source.md](build-from-source.md), `cmake --install build` (or
`make install` inside `build/`) installs:

| What | Destination | Rule |
|---|---|---|
| `qix-serve` (the launcher) | `<prefix>/bin` | `CMakeLists.txt:2389` |
| `tnd-node-router` | `<prefix>/bin` | `CMakeLists.txt:2387` |
| `qix-doctor` (a shell wrapper that runs `python3 -m qix_doctor` with the Python CMake found) | `<prefix>/bin` | `CMakeLists.txt`, next to the `tnd` package install |
| Serving profiles | `<prefix>/share/tnd/serving-profiles` | `CMakeLists.txt:2390-2392` |
| `libtnd_paged_core.so`, and `libtnd_paged_cuda.so` with CUDA | `<prefix>/lib` | `CMakeLists.txt:2385`, `:2394` |
| `libtnd_server.so`, when pybind11 was found | `<prefix>/lib` | `CMakeLists.txt:2448` |
| The `tnd` Python package and its compiled modules | the interpreter's `site-packages` | `CMakeLists.txt:1657-1658`, `:2449` |
| The engine's C++ headers (`*.h`, `*.cuh` under `csrc/`) | `<prefix>/include/tnd` | `CMakeLists.txt:2482` |
| `abi.json`, with CUDA: the torch version, CUDA version and architectures of this build | `<prefix>/share/tnd` | `CMakeLists.txt:2416-2417` |
| `tnd-enable`, `tnd-disable`, `tnd-status` (Linux) | `<prefix>/bin` | `CMakeLists.txt:2489-2500` |

The Python package goes to the first `site-packages` directory of the Python that CMake found
(`CMakeLists.txt:1645-1653`), not under `<prefix>`. Install into a virtual environment if you do
not want it in the system Python.

Some install rules run only when their source is in the tree. Each is guarded, and a missing
source prints a `Skipped:` line at configure time:

| What | Source | In the open tree | Rule |
|---|---|---|---|
| `tnd_autowire.py` and `tnd_autowire.pth`, to `site-packages` | `python/tnd_autowire.{py,pth}` | no: not installed | `CMakeLists.txt:1578-1584`, `:1665-1669` |
| the `transformers_tnd` package, to `site-packages` | `integrations/transformers-tnd/` | no: not installed | `CMakeLists.txt:1585-1592`, `:1676-1681` |
| the `tnd-server` systemd unit and `/etc/tnd-server/tnd-server.conf` | the systemd packaging sources | no: not installed | `CMakeLists.txt:2457-2468` |
| `libtnd_preload.so` | `preload/` | no: not built | `CMakeLists.txt:2356-2360` |
| the TensorRT plugin library | `plugins/` | no: not built | `CMakeLists.txt:2368-2379` |

A tree that still holds those sources builds and installs them. [not-included.md](not-included.md)
lists the parts that are not in the open tree. The `tnd-server` unit in this table belongs to the
licensed package. The open edition's service is `qix`, which the Linux packages install
([linux-packages.md](linux-packages.md)).

You can also run without installing: see "Run from the build tree" on
[build-from-source.md](build-from-source.md).

## Check the install

```bash
qix-serve --help                       # prints the usage line
qix-serve --dry-run --model Qwen/Qwen2.5-7B-Instruct
python3 -c "import tnd, tnd._paged_core; print('ok')"
```

`--dry-run` probes the GPUs, reads the checkpoint's `config.json`, prints the plan and the
commands it would run, and starts nothing. [quickstart.md](quickstart.md) explains its output.

## Common problems

Run `qix-doctor` first ([doctor.md](doctor.md)). It checks the OS, glibc, the NVIDIA driver, each
GPU, `torch`, FlashInfer, `nvcc`, `/dev/shm` and free disk, and prints the fix for each problem it
finds. `qix-doctor --model <id>` also says whether the checkpoint fits the GPUs.

| Symptom | Cause | Fix |
|---|---|---|
| `import tnd` fails with `_paged_core` not loading, and the message names an ABI mismatch | the compiled modules were built for a different Python than the one running | rebuild with the Python you run, and with the `torch` installed in it |
| A second server on the same host stops at start on a port bind | both servers count their internal ports from the same `MASTER_PORT` ([trusted-network.md](trusted-network.md)) | give each server its own `--port` and its own `MASTER_PORT` |
| The server stops with an out-of-memory error while it loads | the weights and the KV pool do not fit this GPU | use a GPU with more memory, or more GPUs; `qix-serve --dry-run` prints the plan first |
| On a B300 the server stops at start-up with `ptxas fatal : Value 'sm_103a' is not defined for option 'gpu-name'` | release 0.1.0 does not install an assembler that knows the B300 | upgrade to 0.1.2 or newer (`pip install -U iturai-qix`), or add the package by hand: `pip install "nvidia-cuda-nvcc-cu12==12.9.*"` |
| On a B300 the server stops with an NVRTC error (`NVRTC_ERROR_INVALID_OPTION`, `invalid value for --gpu-architecture`), or `qix-doctor` warns on its `NVRTC` row | `torch` 2.8.0 installs NVRTC 12.8, which does not know the B300 | `pip install "nvidia-cuda-nvrtc-cu12>=12.9,<13" --no-deps`, then start the server again. `qix-doctor --fix` does the same from the release after 0.1.3 |
| The first start takes minutes | the server loads the weights and records CUDA graphs before it listens | wait for the `TND server listening` line ([quickstart.md](quickstart.md)) |
