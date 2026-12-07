# deploy/install

A one-line installer for Linux x86_64 machines with an NVIDIA GPU.

```bash
curl -fsSL https://raw.githubusercontent.com/Iturintel/qix/main/deploy/install/install.sh | sh
```

| File | What it is |
|---|---|
| `install.sh` | the installer (POSIX `sh`, shellcheck clean). `sh install.sh --help` lists the options. |
| `test.sh` | runs `install.sh` in `ubuntu:22.04`, `ubuntu:24.04` and `rockylinux:9` containers and checks the result. Needs Docker, no GPU. |
| `install_test.py` | pytest checks with no container: refusals (including an installed qix apt/dnf package), the `--dry-run` plan, a cut download |

When the qix apt or dnf package (`deploy/packages`) is installed, `install.sh` stops before writing anything and
prints the package's commands and how to remove it.

The user guide, with every option, path and setting, is
[docs/user/install-script.md](../../docs/user/install-script.md).

## Test it

```bash
deploy/install/test.sh                 # full install with a stand-in wheel, three images
deploy/install/test.sh --dry-run       # --dry-run only, no downloads inside the containers
deploy/install/test.sh ubuntu:24.04    # one image
python3 -m pytest deploy/install/install_test.py
shellcheck -s sh deploy/install/install.sh deploy/install/test.sh
```

The containers run with `--platform linux/amd64`, so they also run on an Apple Silicon Mac (emulated).
