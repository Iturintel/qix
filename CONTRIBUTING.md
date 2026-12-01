<!-- DRAFT. Open points: the sign-off rule in section 4 assumes the Developer Certificate of Origin, which is not signed off yet; the tree has no LICENSE file yet. -->

# Contributing to qix

qix is an LLM inference server. The scheduler, the KV block manager, batch assembly and the HTTP
server run in C++. CUDA kernels do the math. Python loads the model and holds configuration.
Bug reports, documentation fixes, tests, kernels, model support and engine changes are welcome.

| Topic | Where |
|---|---|
| Security reports (do not open a public issue) | [SECURITY.md](SECURITY.md) |
| Conduct | [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) |
| The sign-off text | [DCO](DCO) |
| Third-party code and its licences | [NOTICE](NOTICE) |
| User documentation | [docs/user/index.md](docs/user/index.md) |

## 1. Before you write code

- **Search first.** Look for an open issue or pull request that covers the same change. Comment
  there instead of opening a second one.
- **A bug starts with an issue** that has a reproduction: the commit, the GPU, the command and
  the exact log text. The fix links it.
- **A feature starts with an issue**, not a pull request. A maintainer says whether it fits before
  you spend time on it.

## 2. Build and test

You need CMake 3.22.1 or newer, a C++17 compiler and Python 3.10 or newer. Every requirement, with
the CUDA versions, is on [docs/user/installation.md](docs/user/installation.md). The build
commands are explained on [docs/user/build-from-source.md](docs/user/build-from-source.md).

A host-only build needs no GPU and no CUDA toolkit. It is enough for the engine core, the server
and most tests:

```bash
cmake -S . -B build -DTND_BUILD_TESTS=ON -DTND_DISABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
(cd build && ctest --output-on-failure)                      # the C++ tests
./build/tnd_paged_core_tests --gtest_filter='<Suite.Case>'   # one case
```

Leave out `-DTND_DISABLE_CUDA=ON` to build the GPU kernels with the CUDA toolkit CMake finds.

The core tests are about two tests per engine component. They are listed in
`tests/CORE_SET.json`:

```bash
python3 scripts/core_set.py local --changed    # the core tests of the components you touched
python3 scripts/core_set.py owners <path>      # which component owns a file
```

Update a core test only when your change moves the contract it pins. Do not add a test per
function.

## 3. What a change must show

- **One logical change per pull request.** Say what changed and why. List the commands you ran
  and their exact results.
- **A performance change carries a measurement.** State the GPU, the model, the command and the
  numbers before and after. A kernel is judged by its measured time against the best library
  kernel for the same shape on the same GPU. A claim with no measurement is labelled
  `UNMEASURED`.
- **No hand-set engine values.** Auto-configuration derives every engine setting from the node
  and the checkpoint ([docs/user/configuration.md](docs/user/configuration.md)). A change that
  needs a flag to reach its best speed moves that value into auto-configuration, with the
  measurement behind it.
- **Third-party code is credited.** Code copied or adapted from another project keeps its
  copyright line, and gets a row in [NOTICE](NOTICE).

## 4. Sign your commits

Every commit carries a `Signed-off-by:` line. With it you certify the Developer Certificate of
Origin, whose text is in [DCO](DCO): you wrote the change, or you have the right to submit it.

```bash
git commit -s -m "scheduler: admit prefill rows before decode rows"
```

`-s` adds the line from your `user.name` and `user.email`. Use your real name. A person signs, not
a tool: if an AI tool helped write the change, you still read it, test it and sign it.

## 5. Open the pull request

1. Fork the repository and work on a branch.
2. Run the build and the core tests of the components you touched (section 2).
3. Open the pull request against the default branch. Link the issue.
4. A maintainer reviews it. Push further commits to the same branch; do not open a new pull
   request for the same change.

## 6. Conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).
