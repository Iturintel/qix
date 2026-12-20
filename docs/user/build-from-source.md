# Build from source

This page gives the CMake commands for a host-only build and a CUDA build, the CUDA architectures
a build targets, and the tests. Check the requirements on [installation.md](installation.md)
first.

## Before you build

Both builds need these on the build machine, beside CMake and a C++17 compiler:

- **Rust (`cargo`).** The tokenizer library (tokenizers-cpp) is Rust code that CMake builds with
  `cargo`. Without it the build stops at about 22 % in `libtokenizers_c.a`. Install it with
  [rustup](https://rustup.rs) (the `minimal` profile is enough) and run `source "$HOME/.cargo/env"`.
- **A Python environment with pybind11**, and with the `torch` you will serve with for a CUDA
  build. Activate it before you run CMake:

  ```bash
  python3 -m venv .venv && source .venv/bin/activate
  pip install pybind11 numpy
  # for a CUDA build, the torch that matches your toolkit, for example CUDA 13.0:
  pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu130
  ```

  [installation.md](installation.md) lists the two toolkit and `torch` pairs we built with: CUDA 12.9
  with `torch` 2.8.0, and CUDA 13.0 with `torch` 2.11.0.

## Host-only build (no GPU, no CUDA)

A host-only build holds the C++ scheduler, block manager and batch assembler, the `qix-serve`
launcher, the node router and the unit tests. It cannot serve a model.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTND_BUILD_TESTS=ON -DTND_DISABLE_CUDA=ON
cmake --build build -j"$(nproc)"
```

`TND_DISABLE_CUDA=ON` (`CMakeLists.txt:22`) skips CUDA detection even on a machine that has a
toolkit. Without it, a machine with no CUDA compiler builds host-only anyway
(`CMakeLists.txt:115-120`).

## CUDA build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTND_BUILD_TESTS=ON \
  -DPython_EXECUTABLE="$(which python3)" \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build -j"$(nproc)"
```

`CMAKE_PREFIX_PATH` tells CMake where the `torch` in your Python environment keeps its CMake files.
Without it the configure stops with `Could NOT find Torch` and
`PyTorch not found and TND_REQUIRE_TORCH=ON`.

**Use a new build directory after a host-only build.** CMake remembers `TND_DISABLE_CUDA=ON` in
`build/`, so the command above, run in the same directory, configures a host-only build again and
says nothing. Delete `build/` first, build into another directory (`-B build-cuda`), or pass
`-DTND_DISABLE_CUDA=OFF`.

CMake enables CUDA when it finds a CUDA compiler (`CMakeLists.txt:81-85`) and the driver library
`libcuda.so.1` (`CMakeLists.txt:97-103`). The search also looks in the toolkit's `lib64/stubs`
(`CMakeLists.txt:98-102`), so a build machine with no driver still builds CUDA when the toolkit
ships the stub `libcuda`. A toolkit with neither the driver nor the stub builds host-only and
prints a warning; `-DTND_FORCE_CUDA=ON` (`CMakeLists.txt:15`) builds the CUDA parts
anyway (`CMakeLists.txt:108-110`).

`Python_EXECUTABLE` names the Python interpreter whose `torch` you will serve with. CMake reads
torch's C++ ABI from that interpreter, and an explicit `Python_EXECUTABLE` wins over the first
`python3` on `PATH` (`cmake/TndPackagingContracts.cmake`, `tnd_select_abi_python`).

Measured on a 2x B200 machine with CUDA 13.0 and `torch` 2.11.0, 2026-12-07: the host-only build
took 134 s; the CUDA configure took 212 s and the CUDA build 236 s, and its `build/` holds 3.1 GB.
`./build/tnd-serve --model Qwen/Qwen2.5-7B-Instruct` was ready 191 s after start and answered 64 of
64 requests. A second run on 2026-12-08, on a machine of the same kind with nothing installed
before the first command of this page, took 138 s, 221 s and 240 s for the same three steps; the
server was ready after 156 s and answered 64 of 64. A B300 and CUDA 12.9 were not run from this
page.

The CUDA build compiles many kernel files. On a small machine, lower the job count
(`cmake --build build -j2`) to stay within memory.

## CUDA architectures

When you do not pass `-DCMAKE_CUDA_ARCHITECTURES` (or set the `CUDAARCHS` environment variable),
`tnd_resolve_cuda_architectures` in `cmake/TndPackagingContracts.cmake` builds the same list the
release packages ship, minus what the toolkit cannot emit:

| CUDA toolkit | Architectures built |
|---|---|
| below 12.8 | `80;89;90` |
| 12.8 | `80;89;90;100;120` |
| 12.9 or newer | `80;89;90;100;103;120` |

- `80` is A100. It also runs on 8.6 cards (RTX 30-series, A10, A40).
- `89` is L4, L40S and the RTX 40-series.
- `90` is Hopper (H100, H200).
- `100` is B200 and GB200.
- `103` is B300 and GB300. It is a separate target from `100`.
- `120` is the RTX 50-series and the RTX PRO 6000 Blackwell.

An explicit list is used as given. It may carry an `a` or `f` suffix (`90a`, `100f`) for
architecture-specific instructions; CMake meta-values such as `native` or `all` are refused
(`cmake/TndPackagingContracts.cmake`, `tnd_cuda_architectures_to_torch`).

The configure log prints the list it chose: `Resolved CUDA architectures: ...`
(`CMakeLists.txt:96`).

## Build options

The options that change what is built are declared with `option(...)` in `CMakeLists.txt`. The
ones a user is most likely to touch:

| Option | Default | What it does |
|---|---|---|
| `TND_BUILD_TESTS` | ON | Builds the GoogleTest binaries (`option(TND_BUILD_TESTS ...)` in `CMakeLists.txt`) |
| `TND_DISABLE_CUDA` | OFF | Host-only build even when a toolkit is present |
| `TND_FORCE_CUDA` | OFF | CUDA build without `libcuda.so.1` on the build machine |
| `TND_REQUIRE_TORCH` | ON | Fail the configure when CUDA is on and torch is missing |
| `TND_ENABLE_FP8` | ON | FP8 KV-cache kernels (needs CUDA 11.8 or newer) |
| `TND_ENABLE_FP8_GEMM` | OFF | The FP8 GEMM kernels, and with them the Hopper and Blackwell FP8 kernels and the gpt-oss expert GEMM (see below) |
| `TND_ENABLE_EP` | ON | The expert-parallel all-to-all (needs CUDA, torch and NCCL) |
| `TND_ENABLE_TP` | OFF | The tensor-parallel group (needs CUDA, torch and NCCL) |

Each option's help string in `CMakeLists.txt` says what it needs. None of them is a tuning knob:
the engine picks its run-time settings itself (see [configuration.md](configuration.md)).

### gpt-oss on Hopper needs `TND_ENABLE_FP8_GEMM=ON`

gpt-oss (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`) runs its experts on
`torch.ops.tnd_paged.moe_grouped_gemm_w4a16_sm90`, an sm_90a kernel for H100 and H200. It is
compiled only when all of these hold:

- `-DTND_ENABLE_FP8_GEMM=ON` (default OFF);
- `TND_ENABLE_FP8_SM90` is ON (its default; it is forced OFF without `TND_ENABLE_FP8_GEMM`);
- the CUDA toolkit is 12.0 or newer, and `90` or `90a` is in the architecture list.

The configure log says which: `TND_ENABLE_FP8_SM90: ON (...)`, or a line saying why it is
disabled. Without the kernel, loading gpt-oss on an H100 or H200 stops with
`gpt-oss experts need torch.ops.tnd_paged.moe_grouped_gemm_w4a16_sm90`.

The same option also builds the Blackwell FP8 kernel when `100` or `103` is in the list and the
toolkit is 12.9 or newer. Both kernels compile against CUTLASS 4.x, which CMake fetches beside the
CUTLASS it uses for the rest of the build.

## Build a wheel with `pip` (`CMAKE_ARGS`)

`pip install .` and `pip wheel .` run CMake through `setup.py`, which leaves every option in the
table above at its default except `TND_BUILD_TESTS` (OFF) and, when it finds no `nvcc`,
`TND_DISABLE_CUDA` (ON). Put extra CMake flags in the
`CMAKE_ARGS` environment variable. It is split like a shell command line and added after `setup.py`'s own flags, so a flag
there wins. The architecture list comes from `CUDAARCHS` (see above).

The released wheel is built this way, for gpt-oss on Hopper:

```bash
CUDAARCHS="80;89;90;100;103" CMAKE_ARGS="-DTND_ENABLE_FP8_GEMM=ON" \
  pip wheel . --no-deps --no-build-isolation -w wheels/
```

To check a built wheel for the gpt-oss kernel:

```bash
unzip -p wheels/iturai_qix-*.whl tnd/libtnd_paged_cuda.so > /tmp/libtnd_paged_cuda.so
strings -a /tmp/libtnd_paged_cuda.so | grep -c moe_grouped_gemm_w4a16_sm90   # 0 means it is missing
```

Measured on the clean 2x B200 machine of the CUDA build section, 2026-12-08: the `pip wheel` command
took 400 s and wrote a 23 MB wheel, and the check printed 6.

Only the prebuilt wheels are built with this flag: Python 3.10 to 3.13 for release 0.1.3, and 3.10 and 3.12 before it. `pip install` from the
source distribution, or on another Python version, builds with the CMake defaults and has no
gpt-oss kernel unless you set `CMAKE_ARGS` as above. An activated conda environment with its
compiler packages also exports `CMAKE_ARGS` (an install prefix, find-root modes); `setup.py` passes
those to CMake too, so add your flags to it (`CMAKE_ARGS="$CMAKE_ARGS -DTND_ENABLE_FP8_GEMM=ON"`)
or unset it first.

A build with `TND_ENABLE_FP8_GEMM=ON` also has the FP8 linear op, so `--quantization fp8_e4m3fn`
quantizes the decoder projections to FP8 through cuBLASLt. Without it, that option logs a warning
and runs at full precision. Automatic configuration never picks FP8.

`setup.py` keeps one CMake build directory per Python version under `build/`, and CMake remembers
a `-D` value there. Removing a flag from `CMAKE_ARGS` does not turn it off again: pass the
opposite value (`-DTND_ENABLE_FP8_GEMM=OFF`) or delete `build/`.

## Run from the build tree

The build copies the `tnd` Python package and its compiled modules into `build/tnd/`, so you can
run without installing. The build does not install the Python packages the server imports when it
starts, so install them into the same environment first. Without them each rank exits with
`ModuleNotFoundError: No module named 'transformers'`. The list is the wheel's own
(`BASE_DEPENDENCIES` and `CUDA_DEPENDENCIES` in `setup.py`):

```bash
pip install "transformers>=5.12" "huggingface_hub>=1.5" safetensors "flashinfer-python>=0.6.13,<0.6.18"
export PYTHONPATH="$PWD/build"
./build/tnd-serve --model Qwen/Qwen2.5-7B-Instruct
```

From the build tree, `qix-serve`:

- finds the serving profiles in `csrc/serve_auto/profiles/` (the last place it looks,
  `profile_dir` in `csrc/serve_auto/tnd_serve_main.cpp`);
- finds `tnd-node-router` through `TND_NODE_ROUTER`, else on `PATH`, else next to itself
  (`find_router` in the same file);
- starts each rank as `python3 -m tnd.serve` and prints a `WARN` line, because the rank wrapper
  `tnd-serve-launch` is not on `PATH` (`rank_command` in the same file). That wrapper
  ships with the `.deb` package only, so a build from source always takes this path.
  Pass `--rank-python <path>` to name the interpreter.

## Tests

### C++ unit tests

```bash
ctest --test-dir build --output-on-failure
```

Run it as written, one test at a time. With `-j`, the node router tests start servers that collide
and abort (46 to 51 of about 1,500 tests failed at `-j 16` and `-j 32` on the machine above). On a
CUDA build, stop any server on the machine first: the kernel and allocator tests need the GPUs free.

Measured on the clean 2x B200 machine above, 2026-12-08, serial:

| Build | Tests passed | Time | Failed |
|---|---|---|---|
| Host-only | 1,472 of 1,473 | 214 s | `GrammarCompilerService.ALargeOrDeepSchemaIsCheckedFast` |
| CUDA | 1,501 of 1,506 | 394 s | The same test, and four `TndAllocCApiTest` tests |

Both are known. The first is a timing test with a 200 ms limit that took 223 ms. The four allocator
tests fail on a B200 with both GPUs free: `tnd_alloc_gpu_on` returns 5 (`EIO`). With
`TND_ALLOC_RESERVE_GB=4` three of the four pass. The server on the same build started and
answered 64 of 64 requests.

The test binaries are registered with `gtest_discover_tests`: `tnd_paged_core_tests`,
`tnd_serve_auto_tests`, `tnd_convoy_tests` and `tnd_tp_channel_tests` on every build
(the `gtest_discover_tests` lines of `CMakeLists.txt`), and `tnd_kernel_tests` on a CUDA build.
The kernel tests need a GPU.

### The core set

`tests/CORE_SET.json` names about two tests for each engine component.
`scripts/core_set.py` builds what those tests need into `build-core/` and runs them:

```bash
python3 scripts/core_set.py local             # the whole core set
python3 scripts/core_set.py local --changed   # only the components that own a file you changed
python3 scripts/core_set.py owners csrc/serve_auto/serving_profile.cpp
```

It runs on a CPU-only machine. The Python tests need `torch`, `pytest`, `pytest-timeout` and
`numpy`; a CPU build of torch is enough. Exit code `0` means every test passed, `1` means a test
failed, `2` means the set could not run. A Python test that skips counts as a failure. On a
machine whose GPUs are in use, run it with `CUDA_VISIBLE_DEVICES=""`.

Measured on the same clean machine, 2026-12-08: the whole set passed in 218 s, of which the first
build took 190 s.

## Clean up

A CUDA build directory takes several GB. Delete it when you are done: `rm -rf build build-core`.
