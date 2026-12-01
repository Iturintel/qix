"""Proof that the CI secret scan fails on a secret and passes on a clean tree.

`.github/workflows/secret-scan.yml` runs gitleaks with `.gitleaks.toml`. These tests run
that same binary and config on two temporary directories:

* one holding a planted FAKE token (built at run time from the alphabet, so no literal
  token sits in this file for the repo scan to find): gitleaks must exit non-zero;
* one holding plain text: gitleaks must exit 0.

Two allowlist entries were too wide (review of #1075, recorded in #1090): one hid
`TND_ROUTER_KEY = "<value>"`, the other hid `api_key == "<literal>"`. The near-miss tests
plant both shapes and require a finding; the false-positive tests keep the code shapes
those entries exist for passing. The workflow-shape tests require the scan to run on every
push to `develop` and every pull request into `develop`, with one read-only checkout, and the
tree scan to run from the repository root, where the allowlist's root-anchored paths match
(#1132). The `.gitleaksignore` test plants a token plus its fingerprint and requires the
workflow's own removal line to expose it.

The event tests run the workflow's own step scripts in a temporary git repository: for a
pull request, the config step must pick the base commit's `.gitleaks.toml`, never the
widened copy the pull request carries; the commit-range step must fail on a token that a
pull request (or a push) adds in one commit and removes in the next.

The binary comes from `GITLEAKS_BIN`, else `gitleaks` on PATH. Without one the tests
skip, unless `TND_SECRET_SCAN_REQUIRED=1` (the workflow sets it), where a missing
binary fails the run: a skipped proof is not a proof.

Run: `python3 tests/test_secret_scan_workflow.py` or `pytest tests/test_secret_scan_workflow.py`.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import string
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".gitleaks.toml"
WORKFLOW = ROOT / ".github" / "workflows" / "secret-scan.yml"


def _gitleaks() -> str | None:
    return os.environ.get("GITLEAKS_BIN") or shutil.which("gitleaks")


def _fake_github_token() -> str:
    # 36 characters cut from the alphabet: the shape of a GitHub token, the value of none.
    body = (string.ascii_letters + string.digits)[7:43]
    return "ghp_" + body


def _fake_api_value() -> str:
    # 28 distinct letters and digits cut from the alphabet: high entropy, the value of
    # nothing. generic-api-key wants a digit in the value, so the digits are mixed in.
    return string.ascii_letters[3:15] + string.digits + string.ascii_letters[40:46]


def _scan(directory: Path, *extra: str, config: Path = CONFIG) -> int:
    proc = subprocess.run(
        [_gitleaks(), "dir", ".", "--config", str(config), "--redact",
         "--no-banner", "--log-level", "error", "--exit-code", "1", *extra],
        cwd=directory, capture_output=True, text=True, timeout=120,
    )
    return proc.returncode


def _ignore_file_removal() -> str:
    """The workflow's `rm` of the root `.gitleaksignore`, or "" when it has none."""
    for line in WORKFLOW.read_text().splitlines():
        if line.strip().startswith("rm ") and ".gitleaksignore" in line:
            return line.strip()
    return ""


def _step_script(name: str) -> str:
    """The `run: |` body of the workflow step whose name starts with `name`, dedented."""
    lines = WORKFLOW.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(f"- name: {name}"))
    run = next(i for i in range(start, len(lines)) if lines[i].strip() == "run: |")
    indent = len(lines[run]) - len(lines[run].lstrip())
    body = []
    for line in lines[run + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        body.append(line)
    return textwrap.dedent("\n".join(body)) + "\n"


_GIT_ENV = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                          text=True, env={**os.environ, **_GIT_ENV}).stdout.strip()


def _commit(repo: Path, files: dict[str, str | None], message: str) -> str:
    for rel, content in files.items():
        if content is None:
            (repo / rel).unlink()
        else:
            (repo / rel).write_text(content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _run_step(name: str, repo: Path, runner_temp: Path, **env: str) -> subprocess.CompletedProcess:
    github_env = runner_temp / "github_env"
    github_env.touch()
    full_env = {**os.environ, **_GIT_ENV, "RUNNER_TEMP": str(runner_temp),
                "GITHUB_ENV": str(github_env), "DEFAULT_BRANCH": "develop", **env}
    return subprocess.run(["bash", "-c", _step_script(name)], cwd=repo, env=full_env,
                          capture_output=True, text=True, timeout=120)


class WorkflowShapeTest(unittest.TestCase):
    def test_the_workflow_pins_gitleaks_by_version_and_sha256(self):
        text = WORKFLOW.read_text()
        self.assertRegex(text, r'GITLEAKS_VERSION:\s*"\d+\.\d+\.\d+"')
        self.assertRegex(text, r'GITLEAKS_SHA256:\s*"[0-9a-f]{64}"')
        self.assertIn("sha256sum -c", text)

    def test_the_only_action_is_the_first_party_checkout(self):
        uses = re.findall(r"^\s*-?\s*uses:\s*(\S+)", WORKFLOW.read_text(), re.M)
        self.assertTrue(uses)
        for ref in uses:
            self.assertTrue(ref.startswith("actions/checkout@"), ref)

    def test_the_workflow_runs_on_pushes_to_develop_and_pull_requests_into_develop(self):
        text = WORKFLOW.read_text()
        on_block = text[text.index("\non:\n") + 1:text.index("\npermissions:")]
        self.assertEqual(on_block, "on:\n"
                         "  push:\n    branches: [develop]\n"
                         "  pull_request:\n    branches: [develop]\n")
        # pull_request_target would run develop's copy and scan the head from a subfolder.
        code = "\n".join(l for l in text.splitlines() if not l.strip().startswith("#"))
        self.assertNotIn("pull_request_target", code)
        self.assertNotIn("official-oss-integration", text)

    def test_a_push_to_develop_never_cancels_another_pushs_scan(self):
        text = WORKFLOW.read_text()
        self.assertIn("group: secret-scan-${{ github.event.pull_request.number || github.sha }}", text)
        self.assertIn("cancel-in-progress: ${{ github.event_name == 'pull_request' }}", text)

    def test_one_read_only_checkout_at_the_repository_root(self):
        text = WORKFLOW.read_text()
        self.assertRegex(text, r"(?m)^permissions:\n  contents: read\n\n")
        self.assertEqual(text.count("permissions:"), 1)
        self.assertEqual(len(re.findall(r"(?m)^\s+- uses: actions/checkout@", text)), 1)
        self.assertEqual(len(re.findall(r"(?m)^\s+persist-credentials: false$", text)), 1)
        code = "\n".join(l for l in text.splitlines() if not l.strip().startswith("#"))
        self.assertNotIn("pr-head", code)
        self.assertNotIn("working-directory", code)

    def test_both_scans_read_the_picked_config_from_the_repository_root(self):
        text = WORKFLOW.read_text()
        scan_lines = [l for l in text.splitlines() if '"$GITLEAKS_BIN" ' in l]
        self.assertEqual(len(scan_lines), 2, scan_lines)
        for line in scan_lines:
            self.assertIn('--config "$SCAN_CONFIG"', line)
        # From the root: the allowlist's `paths` are anchored there (`^scripts/...`).
        self.assertIn('"$GITLEAKS_BIN" dir . ', text)
        self.assertIn('"$GITLEAKS_BIN" git . ', text)
        self.assertIn('cp .gitleaks.toml "$cfg"', text)
        self.assertEqual(text.count("--ignore-gitleaks-allow"), 3)  # header + 2 scans
        self.assertEqual(text.count('--gitleaks-ignore-path "$NO_IGNORE_DIR"'), 2)
        # gitleaks reads ./.gitleaksignore whatever --gitleaks-ignore-path says, so the
        # workflow must delete it before the first scan.
        removal = text.find("rm -f ./.gitleaksignore")
        self.assertNotEqual(removal, -1, "the workflow never deletes .gitleaksignore")
        self.assertLess(removal, text.find('"$GITLEAKS_BIN" dir'))

    def test_the_proof_runs_after_both_scans(self):
        text = WORKFLOW.read_text()
        proof = text.find("run: python3 tests/test_secret_scan_workflow.py")
        self.assertNotEqual(proof, -1, "the workflow never runs the proof")
        self.assertGreater(proof, text.rfind('"$GITLEAKS_BIN" git'))
        self.assertGreater(proof, text.rfind('"$GITLEAKS_BIN" dir'))
        # Only one step runs a repository script.
        self.assertEqual(len(re.findall(r"python3 \S+\.py", text)), 1)


class PlantedSecretTest(unittest.TestCase):
    def setUp(self):
        if _gitleaks() is None:
            if os.environ.get("TND_SECRET_SCAN_REQUIRED") == "1":
                self.fail("gitleaks not found and TND_SECRET_SCAN_REQUIRED=1")
            self.skipTest("gitleaks not installed (set GITLEAKS_BIN)")
        self.tmp = Path(tempfile.mkdtemp(prefix="tnd-secret-scan-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_a_planted_fake_token_fails_the_scan(self):
        (self.tmp / "deploy.env").write_text(f"GITHUB_TOKEN={_fake_github_token()}\n")
        self.assertNotEqual(_scan(self.tmp), 0)

    def test_a_secret_assigned_to_a_tnd_name_fails_the_scan(self):
        (self.tmp / "run.sh").write_text(f'TND_ROUTER_KEY = "{_fake_api_value()}"\n')
        self.assertNotEqual(_scan(self.tmp), 0)

    def test_a_key_compared_with_a_literal_fails_the_scan(self):
        (self.tmp / "auth.py").write_text(f'ok = api_key == "{_fake_api_value()}"\n')
        self.assertNotEqual(_scan(self.tmp), 0)

    def test_the_allowlisted_code_shapes_still_pass_the_scan(self):
        (self.tmp / "names.py").write_text('NAMES = ("TND_MAX_PREFILL_TOKENS", "TND_EP_WORLD_SIZE")\n')
        (self.tmp / "plan.md").write_text("Check `key_cache.dtype == kFloat8_e4m3fn` first.\n")
        self.assertEqual(_scan(self.tmp), 0)

    def test_a_gitleaksignore_in_the_tree_cannot_hide_a_finding(self):
        # A pull request can add a token and a .gitleaksignore naming its fingerprints.
        (self.tmp / "deploy.env").write_text(f"GITHUB_TOKEN={_fake_github_token()}\n")
        (self.tmp / ".gitleaksignore").write_text(
            "deploy.env:tnd-env-token-assignment:1\ndeploy.env:github-pat:1\n")
        empty = self.tmp.parent / (self.tmp.name + "-no-ignore")
        empty.mkdir()
        self.addCleanup(shutil.rmtree, empty, True)
        flags = ("--gitleaks-ignore-path", str(empty), "--ignore-gitleaks-allow")
        # The workflow's flags alone do not stop it: gitleaks still reads ./.gitleaksignore.
        self.assertEqual(_scan(self.tmp, *flags), 0)
        # The workflow's own removal line must make the token fail the scan.
        removal = _ignore_file_removal()
        self.assertTrue(removal, "the workflow has no rm of .gitleaksignore")
        subprocess.run(["bash", "-c", removal], cwd=self.tmp, check=True)
        self.assertNotEqual(_scan(self.tmp, *flags), 0)

    def test_a_root_anchored_allowlist_holds_in_a_scan_from_the_root(self):
        # The dummy-V4 builder's digest line is allowlisted by `^scripts/make_dummy_v4\.py$`.
        # Scanned from the root, as the workflow scans, it passes; scanned from one level up
        # (`dir pr-head`, the pull-request scan removed on 2026-11-29) it failed (#1132).
        # The digest is built at run time, so no literal digest sits in this file.
        (self.tmp / "scripts").mkdir()
        digest = hashlib.sha256(b"tnd-secret-scan-fixture").hexdigest()
        (self.tmp / "scripts" / "make_dummy_v4.py").write_text(
            f'DIGESTS = {{\n    "tokenizer.json": "{digest}",\n}}\n')
        self.assertEqual(_scan(self.tmp), 0)
        nested = self.tmp.parent / (self.tmp.name + "-nested")
        (nested / "pr-head").mkdir(parents=True)
        self.addCleanup(shutil.rmtree, nested, True)
        shutil.copytree(self.tmp / "scripts", nested / "pr-head" / "scripts")
        prefixed = subprocess.run(
            [_gitleaks(), "dir", "pr-head", "--config", str(CONFIG), "--redact",
             "--no-banner", "--log-level", "error", "--exit-code", "1"],
            cwd=nested, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(prefixed.returncode, 0, "a root-anchored path matched under a prefix")

    def test_a_clean_directory_passes_the_scan(self):
        (self.tmp / "README.md").write_text("A clean tree: no credentials here.\n")
        self.assertEqual(_scan(self.tmp), 0)


class EventStepTest(unittest.TestCase):
    """The workflow's own step scripts, run in a temporary git repository."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tnd-secret-scan-event-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        self.runner_temp = self.tmp / "runner"
        self.runner_temp.mkdir()
        _git(self.repo, "init", "-q", "-b", "develop")

    def _require_gitleaks(self):
        if _gitleaks() is None:
            if os.environ.get("TND_SECRET_SCAN_REQUIRED") == "1":
                self.fail("gitleaks not found and TND_SECRET_SCAN_REQUIRED=1")
            self.skipTest("gitleaks not installed (set GITLEAKS_BIN)")

    def _pick(self, **env: str) -> str:
        proc = _run_step("Pick the scan config",
                         self.repo, self.runner_temp, **env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return (self.runner_temp / "gitleaks-scan.toml").read_text()

    def _widened_head(self) -> tuple[str, str]:
        """A base with the repo's config; a head that plants a token and allowlists it."""
        base_cfg = CONFIG.read_text()
        base = _commit(self.repo, {".gitleaks.toml": base_cfg, "README.md": "clean\n"}, "base")
        widened = base_cfg + "\n[[allowlists]]\ndescription = \"hide it\"\npaths = ['''deploy\\.env''']\n"
        head = _commit(self.repo, {".gitleaks.toml": widened,
                                   "deploy.env": f"GITHUB_TOKEN={_fake_github_token()}\n"}, "head")
        return base, head

    def test_a_pull_request_is_judged_by_the_base_commits_config(self):
        base, _ = self._widened_head()
        picked = self._pick(EVENT_NAME="pull_request", PR_BASE=base)
        self.assertEqual(picked, CONFIG.read_text())
        if _gitleaks() is None:
            return
        # The pull request's own config hides its token; the picked one does not.
        self.assertEqual(_scan(self.repo, config=self.repo / ".gitleaks.toml"), 0)
        self.assertNotEqual(_scan(self.repo, config=self.runner_temp / "gitleaks-scan.toml"), 0)

    def test_a_pull_request_never_falls_back_to_its_own_config(self):
        # A base with no config and no reachable default branch: gitleaks defaults.
        base = _commit(self.repo, {"README.md": "clean\n"}, "base")
        _commit(self.repo, {".gitleaks.toml": "[allowlist]\npaths = ['''.*''']\n"}, "head")
        picked = self._pick(EVENT_NAME="pull_request", PR_BASE=base)
        self.assertEqual(picked, "[extend]\nuseDefault = true\n")

    def test_a_pull_request_with_no_base_sha_fails_the_config_step(self):
        # `git show :.gitleaks.toml` would read the index: the pull request's own copy.
        self._widened_head()
        proc = _run_step("Pick the scan config", self.repo, self.runner_temp,
                         EVENT_NAME="pull_request", PR_BASE="")
        self.assertNotEqual(proc.returncode, 0)

    def test_a_push_is_judged_by_the_pushed_trees_config(self):
        self._widened_head()
        picked = self._pick(EVENT_NAME="push", PR_BASE="")
        self.assertEqual(picked, (self.repo / ".gitleaks.toml").read_text())

    def _added_then_removed(self) -> tuple[str, str]:
        base = _commit(self.repo, {"README.md": "clean\n"}, "base")
        _commit(self.repo, {"deploy.env": f"GITHUB_TOKEN={_fake_github_token()}\n"}, "add")
        head = _commit(self.repo, {"deploy.env": None}, "remove")
        return base, head

    def _range(self, **env: str) -> subprocess.CompletedProcess:
        empty = self.runner_temp / "no-gitleaksignore"
        empty.mkdir(exist_ok=True)
        return _run_step("Scan the commits", self.repo, self.runner_temp,
                         GITLEAKS_BIN=_gitleaks(), SCAN_CONFIG=str(CONFIG),
                         NO_IGNORE_DIR=str(empty), **env)

    def test_a_token_a_pull_request_adds_and_removes_fails_the_range_scan(self):
        self._require_gitleaks()
        base, head = self._added_then_removed()
        self.assertEqual(_scan(self.repo), 0)  # the tree alone looks clean
        proc = self._range(EVENT_NAME="pull_request", PR_BASE=base, PR_HEAD=head,
                           PUSH_BEFORE="", PUSH_AFTER="")
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_a_token_a_push_adds_and_removes_fails_the_range_scan(self):
        self._require_gitleaks()
        base, head = self._added_then_removed()
        proc = self._range(EVENT_NAME="push", PR_BASE="", PR_HEAD="",
                           PUSH_BEFORE=base, PUSH_AFTER=head)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_a_pull_request_range_with_a_missing_commit_fails(self):
        self._require_gitleaks()
        base, head = self._added_then_removed()
        for pr_base, pr_head in (("", head), (base, ""), ("0" * 40, head), (base, "f" * 40)):
            proc = self._range(EVENT_NAME="pull_request", PR_BASE=pr_base, PR_HEAD=pr_head,
                               PUSH_BEFORE="", PUSH_AFTER="")
            self.assertNotEqual(proc.returncode, 0, (pr_base, pr_head))

    def test_a_clean_range_passes(self):
        self._require_gitleaks()
        base = _commit(self.repo, {"README.md": "clean\n"}, "base")
        head = _commit(self.repo, {"NOTES.md": "still clean\n"}, "more")
        proc = self._range(EVENT_NAME="pull_request", PR_BASE=base, PR_HEAD=head,
                           PUSH_BEFORE="", PUSH_AFTER="")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    sys.exit(0 if unittest.main(exit=False).result.wasSuccessful() else 1)
