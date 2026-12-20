"""Checks of deploy/install/install.sh that need no container and no GPU.

The machine checks read `uname` and `nvidia-smi`, so each test puts fake ones first on PATH. Every run here is a
refusal or a --dry-run, so nothing is installed. deploy/install/test.sh runs the real install in containers.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent / "install.sh"


def _fake_bin(tmp_path: Path, *, machine: str = "x86_64", smi: str | None = "NVIDIA H100 80GB HBM3, 570.86.15") -> Path:
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    (bin_dir / "uname").write_text(
        "#!/bin/sh\ncase \"$1\" in -s) echo Linux ;; -m) echo %s ;; *) echo Linux ;; esac\n" % machine
    )
    if smi is not None:
        (bin_dir / "nvidia-smi").write_text("#!/bin/sh\necho '%s'\n" % smi)
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    return bin_dir


def _run(tmp_path: Path, bin_dir: Path, *args: str) -> subprocess.CompletedProcess:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    # Only the fake bin and the base system folders: a real nvidia-smi or uv on this machine must not leak in.
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(home)}
    return subprocess.run(["sh", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
def test_dry_run_plans_every_step_and_writes_nothing(tmp_path: Path) -> None:
    proc = _run(tmp_path, _fake_bin(tmp_path), "--dry-run", "--version", "0.1.0")
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    home = tmp_path / "home"
    prefix = home / ".local/share/qix"
    assert "found 1 NVIDIA GPU(s): NVIDIA H100 80GB HBM3, driver 570.86.15" in out
    assert "https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-unknown-linux-gnu.tar.gz" in out
    assert "check its sha256 is a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5" in out
    assert "astral.sh/uv" not in out  # no remote shell script runs
    assert f"venv --quiet --python 3.12 --python-preference only-managed --allow-existing --prompt qix {prefix}" in out
    assert f"pip install --python {prefix}/bin/python iturai-qix==0.1.0" in out
    # A two-line command, not a symlink: the package's qix-serve finds tnd-serve beside its own $0.
    assert f"+ write {home}/.local/bin/qix-serve (mode 0755):" in out
    assert f'  | exec "{prefix}/bin/qix-serve" "$@"' in out
    assert f"--no-deps flashinfer-jit-cache==<flashinfer-python version> --index-url https://flashinfer.ai/whl/cu128" in out
    assert f"{prefix}/bin/qix-doctor" in out
    assert list(home.iterdir()) == []  # a dry run creates nothing


@pytest.mark.parametrize(
    "machine, smi, expected",
    [
        ("aarch64", "NVIDIA GH200 480GB, 570.86.15", "wheels for x86_64 only; this machine is aarch64"),
        ("x86_64", None, "nvidia-smi is not on PATH"),
        ("x86_64", "Tesla T4, 470.82.01", "driver 470.82.01 is older than 525"),
    ],
)
def test_unsupported_machine_refuses_with_the_fix(tmp_path: Path, machine: str, smi: str | None, expected: str) -> None:
    bin_dir = _fake_bin(tmp_path, machine=machine, smi=smi)
    proc = _run(tmp_path, bin_dir, "--dry-run")
    assert proc.returncode == 1
    assert expected in proc.stderr
    assert "rerun with --force" in proc.stderr
    forced = _run(tmp_path, bin_dir, "--dry-run", "--force")
    assert forced.returncode == 0, forced.stderr
    assert "continuing because of --force" in forced.stderr


@pytest.mark.parametrize("keep", [0.25, 0.5, 0.9, 0.999])
def test_a_cut_download_does_nothing(tmp_path: Path, keep: float) -> None:
    # `curl | sh` runs whatever arrived. Every line but the last defines a function, so a cut file must print
    # nothing and create nothing, whether it ends inside a function (a parse error) or just before `main "$@"`.
    lines = SCRIPT.read_text().splitlines(keepends=True)
    assert lines[-1].strip() == 'main "$@"'
    cut = tmp_path / "cut.sh"
    cut.write_text("".join(lines[: min(int(len(lines) * keep), len(lines) - 1)]))
    home = tmp_path / "home"
    home.mkdir()
    env = {"PATH": f"{_fake_bin(tmp_path)}:/usr/bin:/bin", "HOME": str(home)}
    proc = subprocess.run(["sh", str(cut), "--version", "0.1.0"], env=env, capture_output=True, text=True, timeout=60)
    assert proc.stdout == ""
    assert list(home.iterdir()) == []


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
@pytest.mark.parametrize("prefix", ["{home}", "{home}/", "{home}//", "/", "/opt/", "/usr/local/", "/var//lib/", "/usr/share"])
def test_prefix_that_is_a_system_or_home_folder_is_refused(tmp_path: Path, prefix: str) -> None:
    # --uninstall deletes the prefix, so a trailing slash must not slip the home folder or /opt past the checks.
    home = tmp_path / "home"
    home.mkdir()
    (home / "keep.txt").write_text("mine")
    bin_dir = _fake_bin(tmp_path)
    for args in (["--dry-run", "--version", "0.1.0"], ["--dry-run", "--uninstall"], ["--uninstall"]):
        proc = _run(tmp_path, bin_dir,
                    *args, "--prefix", prefix.format(home=home))
        assert proc.returncode == 1, (args, proc.stdout)
        assert "rm -rf" not in proc.stdout
    assert (home / "keep.txt").read_text() == "mine"


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
def test_prefix_holding_other_files_is_refused_and_never_deleted(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("mine")
    bin_dir = _fake_bin(tmp_path)
    proc = _run(tmp_path, bin_dir, "--dry-run", "--version", "0.1.0", "--prefix", f"{work}/")
    assert proc.returncode == 1
    assert "already holds files and no qix install" in proc.stderr
    # Even with an install marker made by hand, uninstall deletes only a prefix the script recorded as its own.
    (work / ".qix-install").mkdir()
    (work / "pyvenv.cfg").write_text("")
    proc = _run(tmp_path, bin_dir, "--uninstall", "--prefix", str(work))
    assert proc.returncode == 0, proc.stderr
    assert "left alone" in proc.stderr
    assert (work / "notes.txt").read_text() == "mine"


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
def test_index_url_puts_pypi_first(tmp_path: Path) -> None:
    proc = _run(tmp_path, _fake_bin(tmp_path), "--dry-run", "--version", "0.1.0rc2", "--index-url",
                "https://test.pypi.org/simple/")
    assert proc.returncode == 0, proc.stderr
    assert ("iturai-qix==0.1.0rc2 --index-url https://test.pypi.org/simple/ "
            "--extra-index-url https://pypi.org/simple/") in proc.stdout


def _service_program(tmp_path: Path) -> Path:
    # Pull service_text out of the script and render it for a prefix under tmp_path, with a fake qix-serve that
    # prints its arguments, one per line, and the cache settings it was given.
    text = SCRIPT.read_text()
    func = text[text.index("service_text() {"):text.index("\nunit_text() {")]
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    serve = prefix / "bin" / "qix-serve"
    serve.write_text('#!/bin/sh\nfor a in "$@"; do echo "arg=$a"; done\n'
                     'echo "cache=$QIX_CACHE_DIR startup=$TND_STARTUP_CACHE_DIR"\n'
                     'echo "env_args=${QIX_ARGS-unset}"\n')
    serve.chmod(0o755)
    env = {"PATH": "/usr/bin:/bin", "PREFIX": str(prefix), "ENV_PATH": "/etc/qix/qix.env",
           "SERVICE_CACHE": "/var/lib/qix/qix"}
    out = subprocess.run(["sh", "-c", func + "service_text"], env=env, capture_output=True, text=True, check=True)
    program = tmp_path / "qix-service"
    program.write_text(out.stdout)
    return program


@pytest.mark.skipif(os.name != "posix", reason="runs sh")
def test_service_splits_qix_args_like_a_shell_and_never_globs(tmp_path: Path) -> None:
    program = _service_program(tmp_path)
    (tmp_path / "decoy.txt").write_text("")
    base = {"PATH": "/usr/bin:/bin", "QIX_MODEL": "m"}
    proc = subprocess.run([sys.executable, str(program)], cwd=tmp_path, capture_output=True, text=True,
                          env={**base, "QIX_ARGS": '--plugin-config "my plugins.json" * $HOME'})
    assert proc.returncode == 0, proc.stderr
    args = [line[4:] for line in proc.stdout.splitlines() if line.startswith("arg=")]
    assert args == ["--model", "m", "--host", "127.0.0.1", "--port", "8000",
                    "--plugin-config", "my plugins.json", "*", "$HOME"]
    assert "cache=/var/lib/qix/qix startup=/var/lib/qix/qix/startup" in proc.stdout
    assert "env_args=unset" in proc.stdout  # not passed on, so qix-serve cannot apply it twice
    proc = subprocess.run([sys.executable, str(program)], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert proc.returncode == 78
    assert "set QIX_MODEL in /etc/qix/qix.env" in proc.stderr


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
def test_prefix_owned_by_a_system_package_is_refused(tmp_path: Path) -> None:
    bin_dir = _fake_bin(tmp_path)
    fake = bin_dir / "dpkg-query"
    fake.write_text('#!/bin/sh\necho "qix: $2"\n')
    fake.chmod(0o755)
    prefix = tmp_path / "pkg"
    for args in (["--dry-run", "--version", "0.1.0"], ["--uninstall"]):
        proc = _run(tmp_path, bin_dir, *args, "--prefix", str(prefix))
        assert proc.returncode == 1, (args, proc.stdout)
        assert "belongs to the system package qix" in proc.stderr


def _fake_package_tool(bin_dir: Path, tool: str, installed: dict[str, str]) -> None:
    # A fake dpkg-query or rpm that reports the packages in `installed` (name -> dpkg status) and owns no file.
    if tool == "dpkg-query":
        cases = "".join(f'    {name}) echo "{status}"; exit 0 ;;\n' for name, status in installed.items())
        body = f'if [ "$1" = -W ]; then\n  case "$3" in\n{cases}  esac\n  exit 1\nfi\nexit 1\n'
    else:
        names = " ".join(installed)
        body = (f'if [ "$1" = -q ] && [ "$2" = --quiet ]; then\n'
                f'  case " {names} " in *" $3 "*) exit 0 ;; esac\nfi\nexit 1\n')
    fake = bin_dir / tool
    fake.write_text("#!/bin/sh\n" + body)
    fake.chmod(0o755)


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
@pytest.mark.parametrize("tool, manager", [("dpkg-query", "apt"), ("rpm", "dnf")])
def test_installed_qix_package_stops_before_any_write(tmp_path: Path, tool: str, manager: str) -> None:
    # The apt/dnf package already gives /usr/bin/qix-serve and qix.service: the script must stop before it writes
    # ~/.local/bin wrappers or a unit, even with --force and even before the machine checks (no nvidia-smi here).
    bin_dir = _fake_bin(tmp_path, smi=None)
    _fake_package_tool(bin_dir, tool, {"qix": "install ok installed",
                                       "qix-runtime-cu12-torch": "install ok installed"})
    home = tmp_path / "home"
    for args in (["--dry-run", "--version", "0.1.0"], ["--version", "0.1.0", "--force"],
                 ["--dry-run", "--service", "--model", "m"]):
        proc = _run(tmp_path, bin_dir, *args)
        assert proc.returncode == 1, (args, proc.stdout)
        err = proc.stderr
        assert f"the qix system package is installed ({manager}: qix qix-runtime-cu12-torch)" in err
        assert "/usr/bin/qix-serve" in err
        assert "set QIX_MODEL in /etc/qix/qix.env, then: sudo systemctl enable --now qix" in err
        assert f"remove the package first: sudo {manager} remove qix qix-runtime-cu12-torch" in err
        assert "nvidia-smi" not in err  # stopped before the machine checks
        assert "+ " not in proc.stdout  # no action printed, so none taken
    assert list(home.iterdir()) == []


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
def test_removed_package_with_kept_settings_does_not_stop_the_install(tmp_path: Path) -> None:
    # `apt remove qix` keeps /etc/qix/qix.env, and dpkg then reports "deinstall ok config-files": not installed.
    bin_dir = _fake_bin(tmp_path)
    _fake_package_tool(bin_dir, "dpkg-query", {"qix": "deinstall ok config-files"})
    proc = _run(tmp_path, bin_dir, "--dry-run", "--version", "0.1.0")
    assert proc.returncode == 0, proc.stderr
    assert "system package" not in proc.stderr


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
def test_user_uninstall_still_works_beside_the_package(tmp_path: Path) -> None:
    # An install made by this script before the package arrived must stay removable; only its own files go.
    bin_dir = _fake_bin(tmp_path)
    _fake_package_tool(bin_dir, "dpkg-query", {"qix": "install ok installed"})
    proc = _run(tmp_path, bin_dir, "--uninstall")
    assert proc.returncode == 0, proc.stderr
    assert "no qix environment at" in proc.stdout


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
def test_a_uv_download_with_the_wrong_hash_is_deleted_unopened(tmp_path: Path) -> None:
    bin_dir = _fake_bin(tmp_path)
    # A download that is not the pinned archive, and a python3 whose pip fails, so nothing else installs uv.
    (bin_dir / "curl").write_text(
        '#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = -o ] && { echo "not uv" > "$2"; exit 0; }; shift; done; exit 1\n')
    (bin_dir / "python3").write_text("#!/bin/sh\nexit 1\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    proc = _run(tmp_path, bin_dir, "--version", "0.1.0")
    assert proc.returncode != 0
    assert "the uv download's SHA-256 is" in proc.stderr and "it was deleted unopened" in proc.stderr
    tools = tmp_path / "home/.local/share/qix/.qix-tools"
    assert not list(tools.glob("*.tar.gz")) and not (tools / "bin/uv").exists()


_COMPILERS = {"gcc", "cc", "clang", "c++", "g++", "clang++", "c89", "c99"}
# The machine's own package managers and sudo stay off PATH too: only the fakes a test writes may answer.
_HIDDEN = _COMPILERS | {"apt-get", "dnf", "yum", "zypper", "sudo"}


def _no_compiler_path(tmp_path: Path, bin_dir: Path) -> str:
    """PATH with the fake bin first and every system tool except a C or C++ compiler."""
    sysbin = tmp_path / "sysbin"
    sysbin.mkdir()
    for d in ("/usr/bin", "/bin"):
        for f in Path(d).iterdir():
            if f.name in _HIDDEN or f.name.startswith(("gcc-", "x86_64-linux-gnu-gcc")) or (sysbin / f.name).exists():
                continue
            if os.access(f, os.X_OK):
                (sysbin / f.name).symlink_to(f)
    return f"{bin_dir}:{sysbin}"


def _run_path(tmp_path: Path, path: str, *args: str) -> subprocess.CompletedProcess:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {"PATH": path, "HOME": str(home)}
    return subprocess.run(["sh", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
@pytest.mark.parametrize("manager, line", [
    ("apt-get", "+ sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++"),
    ("dnf", "+ sudo dnf install -y gcc-c++"),
    ("zypper", "+ sudo zypper --non-interactive install gcc-c++"),
])
def test_no_c_compiler_installs_gpp_with_the_package_manager(tmp_path: Path, manager: str, line: str) -> None:
    bin_dir = _fake_bin(tmp_path)
    for tool in (manager, "sudo"):
        (bin_dir / tool).write_text("#!/bin/sh\nexit 0\n")
        (bin_dir / tool).chmod(0o755)
    path = _no_compiler_path(tmp_path, bin_dir)
    proc = _run_path(tmp_path, path, "--dry-run", "--version", "0.1.0")
    assert proc.returncode == 0, proc.stderr
    assert "no C compiler found; installing" in proc.stdout
    assert line in proc.stdout

    skipped = _run_path(tmp_path, path, "--dry-run", "--version", "0.1.0", "--no-system-packages")
    assert skipped.returncode == 0, skipped.stderr
    assert line not in skipped.stdout
    assert "no C compiler found. Install one before the first qix-serve" in skipped.stderr


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
def test_a_machine_with_a_compiler_installs_no_system_package(tmp_path: Path) -> None:
    bin_dir = _fake_bin(tmp_path)
    for tool in ("apt-get", "sudo", "gcc"):
        (bin_dir / tool).write_text("#!/bin/sh\nexit 0\n")
        (bin_dir / tool).chmod(0o755)
    proc = _run_path(tmp_path, _no_compiler_path(tmp_path, bin_dir), "--dry-run", "--version", "0.1.0")
    assert proc.returncode == 0, proc.stderr
    assert "apt-get install" not in proc.stdout
    assert "no C compiler" not in proc.stdout + proc.stderr


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="the non-root layout is under test")
def test_a_plain_cc_is_not_a_compiler_triton_finds(tmp_path: Path) -> None:
    # Triton takes CC, else gcc, else clang (runtime/build.py); `cc` alone does not stop the install.
    bin_dir = _fake_bin(tmp_path)
    for tool in ("apt-get", "sudo", "cc"):
        (bin_dir / tool).write_text("#!/bin/sh\nexit 0\n")
        (bin_dir / tool).chmod(0o755)
    proc = _run_path(tmp_path, _no_compiler_path(tmp_path, bin_dir), "--dry-run", "--version", "0.1.0")
    assert proc.returncode == 0, proc.stderr
    assert "apt-get install -y --no-install-recommends g++" in proc.stdout
