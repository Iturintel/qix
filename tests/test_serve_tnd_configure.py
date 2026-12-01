"""The command an operator runs after installing the package.

Two properties carry the weight here. It writes three keys and leaves every
other byte of /etc/tnd-server/tnd-server.conf alone -- including the file's mode
and ownership, which a fresh temp file does not inherit. And it never invents a
model, a commit or a workload: everything it offers comes from the registry's
approved entries, and anything else is refused by name.
"""
import contextlib
import importlib.util
import io
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from unittest import mock

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "scripts", "deb", "tnd-configure")
SHIPPED_CONF = os.path.join(REPO, "scripts", "systemd", "tnd-server.conf")


def _load_script():
    """Load a shipped executable that has no .py extension.

    `import` cannot find it, so the loader is named explicitly. Any test of
    another scripts/deb/* tool needs the same three lines.
    """
    loader = SourceFileLoader("tnd_configure", SCRIPT)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


cfg = _load_script()

SHA_GLM = "1" * 40
SHA_QWEN = "2" * 40


def _profile(approval="approved_to_ship", **over):
    prof = {
        "values": {"temperature": 0.2, "top_p": 0.95},
        "source": "owner_prepared_config",
        "source_ref": "https://example.invalid/approval",
        "approval": approval,
    }
    if approval == "approved_to_ship":
        prof["approval_basis"] = "owner_approval"
    prof.update(over)
    return prof


def _registry(approval="approved_to_ship"):
    """Two families, so the family menu has something to choose between."""
    return {
        "registry_version": "0",
        "entries": [
            {
                "family": "GLM",
                "model": "GLM Edge 1.5B Chat",
                "model_id": "THUDM/glm-edge-1.5b-chat",
                "revision": SHA_GLM,
                "architecture": "GlmForCausalLM",
                "limitations": [],
                "profiles": {
                    "code": _profile(approval),
                    "general": _profile(approval),
                },
            },
            {
                "family": "Qwen",
                "model": "Qwen2.5 1.5B Instruct",
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "revision": SHA_QWEN,
                "architecture": "Qwen2ForCausalLM",
                "limitations": ["MTP is unbuilt on this checkpoint"],
                "profiles": {"streaming": _profile(approval)},
            },
        ],
    }


# A conffile shaped like the one the package ships: a comment block, keys this
# tool must not touch, and two owned keys present only as comments.
CONFFILE_BODY = f"""# TensorNativeDriver OpenAI server configuration (systemd EnvironmentFile).
# This file is a dpkg conffile: your edits are preserved across upgrades.

TND_MODEL={cfg.PACKAGED_MODEL}
TND_HOST=0.0.0.0
TND_PORT=8000

# KV cache + batching.
TND_MAX_NUM_SEQS=64
TND_MAX_NUM_BATCHED_TOKENS=8192

# TND_SAMPLING_PROFILE=
# TND_MODEL_REVISION=
FLASHINFER_DISABLE_VERSION_CHECK=1
"""


class Configurator(unittest.TestCase):
    """A temp conffile and a fixture registry, driven through main()."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

        self.conf = os.path.join(self.tmp, "tnd-server.conf")
        self.write_conf(CONFFILE_BODY)
        patch = mock.patch.object(cfg, "CONFFILE", self.conf)
        patch.start()
        self.addCleanup(patch.stop)

        self.use_registry(_registry())

        # Root is what the tool demands; the one test that checks the refusal
        # overrides this back.
        euid = mock.patch("os.geteuid", return_value=0)
        euid.start()
        self.addCleanup(euid.stop)

    def write_conf(self, body):
        with open(self.conf, "w", encoding="utf-8") as f:
            f.write(body)
        self.before = body

    def use_registry(self, doc):
        path = os.path.join(self.tmp, "registry.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(doc, f)
        # The one fixture seam, shared with the launcher: TND_SAMPLING_PROFILES.
        env = mock.patch.dict(os.environ, {"TND_SAMPLING_PROFILES": path})
        env.start()
        self.addCleanup(env.stop)
        return path

    def run_tool(self, *argv, answers=None):
        """Returns (exit code, stdout, stderr). No answers means stdin is closed."""
        side_effect = list(answers) if answers is not None else EOFError
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("builtins.input", side_effect=side_effect):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cfg.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def now(self):
        with open(self.conf, "r", encoding="utf-8") as f:
            return f.read()

    def values(self):
        return cfg._read_conf(self.conf)

    def assertUnchanged(self):
        self.assertEqual(self.now(), self.before)

    def assertNoTempFileLeft(self):
        leftovers = [n for n in os.listdir(self.tmp) if n.startswith(".tnd-configure")]
        self.assertEqual(leftovers, [])


# What the bytes a client installs actually offer: one family, two models, two
# workloads each. Menu positions are `sorted()`, so the order here is the order
# an operator types. Every cell is exercised, because a menu that ignored the
# answer and took the first option would pass a test that only ever answers 1.
SHIPPED_MENU = [
    # (model answer, workload answer, model_id, revision, workload)
    ("1", "1", "Qwen/Qwen2.5-7B-Instruct",
     "a09a35458c702b33eeacc393d103063234e8bc28", "code"),
    ("1", "2", "Qwen/Qwen2.5-7B-Instruct",
     "a09a35458c702b33eeacc393d103063234e8bc28", "general"),
    ("2", "1", "Qwen/Qwen2.5-Coder-7B-Instruct",
     "c03e6d358207e414f1eca0bb1891e29f1db0e242", "code"),
    ("2", "2", "Qwen/Qwen2.5-Coder-7B-Instruct",
     "c03e6d358207e414f1eca0bb1891e29f1db0e242", "general"),
]

# The two visible ways to decline. Both are asserted present somewhere and
# absent somewhere else, so a typo in either string reddens rather than passing
# every assertNotIn by accident.
CONSENT_TITLE = "Use TND automatic model configuration?"
ABORT_LINE = "0) Abort automatic configuration"
SKIP_NOTICE = "Automatic configuration skipped. No settings changed."

# Shipped but approved for nothing, so no menu may ever name them.
SHIPPED_HIDDEN = (
    "Qwen/Qwen2.5-Coder-32B-Instruct",
    "zai-org/GLM-5.2",
    "zai-org/GLM-5.2-FP8",
    "deepseek-ai/DeepSeek-V3.1",
)


class Writing(Configurator):
    def test_the_registry_the_package_ships_configures_the_box(self):
        # No fixture seam: the menus are built from the bytes a client installs.
        # The shipped file carries six entries and twelve profiles; four profiles
        # on two models are approved, so the family menu has one option and the
        # model and workload menus have two each.
        env = dict(os.environ)
        env.pop("TND_SAMPLING_PROFILES", None)
        for model_answer, workload_answer, model_id, revision, workload in SHIPPED_MENU:
            with self.subTest(model=model_id, workload=workload):
                self.write_conf(CONFFILE_BODY)
                with mock.patch.dict(os.environ, env, clear=True):
                    code, out, err = self.run_tool(
                        answers=["1", "1", model_answer, workload_answer]
                    )
                self.assertEqual(code, 0, err)
                self.assertEqual(self.values()["TND_MODEL"], model_id)
                self.assertEqual(self.values()["TND_MODEL_REVISION"], revision)
                self.assertEqual(self.values()["TND_SAMPLING_PROFILE"], workload)
                # The model it is about to write is named before it writes,
                # because it is not the checkpoint the conffile shipped.
                self.assertIn("Qwen2.5", out)
                for hidden in SHIPPED_HIDDEN:
                    self.assertNotIn(hidden, out)

    def test_answering_the_three_prompts_writes_the_three_keys(self):
        # Families sorted: 1) GLM 2) Qwen. GLM's workloads sorted: 1) code
        # 2) general. Answering 2 rather than 1 is the point: a menu that ignored
        # the answer and took the first workload would pass a 1 here.
        code, out, err = self.run_tool(answers=["1", "1", "1", "2"])
        self.assertEqual(code, 0, err)
        self.assertEqual(self.values()["TND_MODEL"], "THUDM/glm-edge-1.5b-chat")
        self.assertEqual(self.values()["TND_MODEL_REVISION"], SHA_GLM)
        self.assertEqual(self.values()["TND_SAMPLING_PROFILE"], "general")
        self.assertIn("temperature=0.2", out)

    def test_every_other_line_of_the_conffile_is_untouched(self):
        code, _, err = self.run_tool("--family", "Qwen", "--model",
                                     "Qwen/Qwen2.5-1.5B-Instruct",
                                     "--workload", "streaming")
        self.assertEqual(code, 0, err)

        def unowned(text):
            return [line for line in text.splitlines()
                    if cfg._assignment(line)[0] not in cfg.OWNED_KEYS]

        self.assertEqual(unowned(self.now()), unowned(self.before))
        # The commented placeholders were rewritten where they stood, so no
        # duplicate assignment was appended.
        self.assertEqual(self.now().count("TND_SAMPLING_PROFILE="), 1)
        self.assertEqual(self.now().count("TND_MODEL_REVISION="), 1)

    def test_a_key_the_file_lacks_is_appended(self):
        self.write_conf("TND_MODEL=%s\nTND_PORT=8000\n" % cfg.PACKAGED_MODEL)
        code, _, err = self.run_tool("--family", "GLM", "--model",
                                     "THUDM/glm-edge-1.5b-chat",
                                     "--workload", "code")
        self.assertEqual(code, 0, err)
        self.assertIn("TND_PORT=8000", self.now())
        self.assertEqual(self.values()["TND_SAMPLING_PROFILE"], "code")

    def test_mode_and_ownership_survive_the_write(self):
        # A fresh NamedTemporaryFile is 0600 owned by the caller, so without the
        # copy step the swap would tighten a conffile other readers need.
        groups = [g for g in os.getgroups() if g != os.stat(self.conf).st_gid]
        if not groups:
            self.skipTest("no second group this user belongs to")
        os.chmod(self.conf, 0o644)
        os.chown(self.conf, -1, groups[0])
        before = os.stat(self.conf)

        code, _, err = self.run_tool("--family", "GLM", "--model",
                                     "THUDM/glm-edge-1.5b-chat",
                                     "--workload", "general")
        self.assertEqual(code, 0, err)

        after = os.stat(self.conf)
        self.assertEqual(stat.S_IMODE(after.st_mode), 0o644)
        self.assertEqual((after.st_uid, after.st_gid), (before.st_uid, before.st_gid))

    def test_a_failed_swap_leaves_the_original_and_no_temp_file(self):
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            code, _, err = self.run_tool("--family", "GLM", "--model",
                                         "THUDM/glm-edge-1.5b-chat",
                                         "--workload", "code")
        self.assertEqual(code, 1)
        self.assertIn("unchanged", err)
        self.assertUnchanged()
        self.assertNoTempFileLeft()


class AlreadyConfigured(Configurator):
    def test_a_written_profile_reports_and_writes_nothing(self):
        self.write_conf(CONFFILE_BODY + "TND_SAMPLING_PROFILE=code\n")
        code, out, err = self.run_tool(answers=["1", "1", "1"])
        self.assertEqual(code, 0, err)
        self.assertIn("already configured", out)
        self.assertIn("--reconfigure", out)
        self.assertUnchanged()

    def test_a_hand_pinned_revision_alone_counts_as_configured(self):
        # Wide enough that a pinned revision is not mistaken for a fresh box.
        self.write_conf(CONFFILE_BODY + f"TND_MODEL_REVISION={SHA_QWEN}\n")
        code, out, err = self.run_tool()
        self.assertEqual(code, 0, err)
        self.assertIn("TND_MODEL_REVISION", out)
        self.assertUnchanged()

    def test_an_emptied_model_assignment_counts_as_configured(self):
        # An operator who blanked the value rather than deleting the line has
        # touched a key this tool owns. Truthiness would read that as a fresh
        # box and rewrite it without --reconfigure.
        self.write_conf(CONFFILE_BODY.replace(
            f"TND_MODEL={cfg.PACKAGED_MODEL}", "TND_MODEL="))
        code, out, err = self.run_tool(answers=["1", "1", "1"])
        self.assertEqual(code, 0, err)
        self.assertIn("already configured", out)
        self.assertIn("TND_MODEL", out)
        self.assertUnchanged()

    def test_a_conffile_with_no_model_line_at_all_is_not_configured(self):
        # Absence is not a customisation. The distinction is the whole reason
        # the predicate asks about presence rather than truth.
        self.write_conf("TND_PORT=8000\n")
        self.assertEqual(cfg.configured_reasons(self.values()), [])

    def test_a_model_other_than_the_packaged_one_counts_as_configured(self):
        self.write_conf(CONFFILE_BODY.replace(
            f"TND_MODEL={cfg.PACKAGED_MODEL}", "TND_MODEL=meta-llama/Llama-3-8B"))
        code, out, err = self.run_tool()
        self.assertEqual(code, 0, err)
        self.assertIn("meta-llama/Llama-3-8B", out)
        self.assertUnchanged()

    def test_tuning_a_key_this_tool_does_not_own_is_not_being_configured(self):
        # Narrower than a whole-file checksum on purpose.
        self.write_conf(CONFFILE_BODY.replace(
            "TND_MAX_NUM_SEQS=64", "TND_MAX_NUM_SEQS=256"))
        code, _, err = self.run_tool("--family", "GLM", "--model",
                                     "THUDM/glm-edge-1.5b-chat",
                                     "--workload", "code")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.values()["TND_SAMPLING_PROFILE"], "code")
        self.assertIn("TND_MAX_NUM_SEQS=256", self.now())

    def test_reconfigure_rewrites_a_configured_box(self):
        self.write_conf(CONFFILE_BODY + "TND_SAMPLING_PROFILE=general\n")
        code, _, err = self.run_tool("--reconfigure", "--family", "Qwen",
                                     "--model", "Qwen/Qwen2.5-1.5B-Instruct",
                                     "--workload", "streaming")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.values()["TND_SAMPLING_PROFILE"], "streaming")
        self.assertEqual(self.values()["TND_MODEL_REVISION"], SHA_QWEN)

    def test_a_configured_box_reports_even_when_the_registry_is_unusable(self):
        # The report says nothing about the registry, so it must not depend on
        # one being readable.
        self.write_conf(CONFFILE_BODY + "TND_SAMPLING_PROFILE=code\n")
        with mock.patch.dict(os.environ,
                             {"TND_SAMPLING_PROFILES": os.path.join(self.tmp, "gone.yaml")}):
            code, out, err = self.run_tool()
        self.assertEqual(code, 0, err)
        self.assertIn("already configured", out)
        self.assertUnchanged()


class Refusals(Configurator):
    def test_non_root_refuses_and_names_sudo(self):
        with mock.patch("os.geteuid", return_value=1000):
            code, _, err = self.run_tool(answers=["1", "1", "1"])
        self.assertEqual(code, 1)
        self.assertIn("sudo tnd-configure", err)
        self.assertUnchanged()

    def test_a_registry_with_no_entries_refuses_and_names_the_file(self):
        # A dormant package tells the operator there is nothing to choose
        # rather than showing an empty menu. The shipped file is no longer that
        # case, so the empty registry is written here explicitly.
        path = self.use_registry({"registry_version": "0", "entries": []})
        code, _, err = self.run_tool(answers=["1", "1", "1"])
        self.assertEqual(code, 1)
        self.assertIn(path, err)
        self.assertUnchanged()

    def test_a_candidate_only_registry_refuses_by_name(self):
        path = self.use_registry(_registry(approval="candidate"))
        code, _, err = self.run_tool(answers=["1", "1", "1"])
        self.assertEqual(code, 1)
        self.assertIn(path, err)
        self.assertIn("approved profile", err)
        self.assertUnchanged()

    def test_a_package_without_the_registry_refuses_rather_than_tracebacks(self):
        # An installed package older than this feature has a tnd package with no
        # sampling_profiles in it. Measured on a box running 4.5.7.
        with mock.patch.object(cfg, "_import_resolver",
                               side_effect=ModuleNotFoundError(
                                   "No module named 'tnd.sampling_profiles'")):
            code, _, err = self.run_tool(answers=["1"])
        self.assertEqual(code, 1)
        self.assertIn("upgrade tensor-native-driver", err)
        self.assertUnchanged()

    def test_an_unreadable_registry_refuses_naming_the_path(self):
        missing = os.path.join(self.tmp, "absent.yaml")
        with mock.patch.dict(os.environ, {"TND_SAMPLING_PROFILES": missing}):
            code, _, err = self.run_tool(answers=["1"])
        self.assertEqual(code, 1)
        self.assertIn(missing, err)
        self.assertUnchanged()

    def test_an_unknown_family_is_refused_by_name(self):
        code, _, err = self.run_tool("--family", "Mistral", "--model", "x",
                                     "--workload", "code")
        self.assertEqual(code, 1)
        self.assertIn("Mistral", err)
        self.assertIn("GLM", err)
        self.assertUnchanged()

    def test_an_unknown_model_is_refused_by_name(self):
        code, _, err = self.run_tool("--family", "GLM", "--model",
                                     "THUDM/glm-edge-4b-chat", "--workload", "code")
        self.assertEqual(code, 1)
        self.assertIn("THUDM/glm-edge-1.5b-chat", err)
        self.assertUnchanged()

    def test_a_workload_the_entry_lacks_is_refused_by_name(self):
        code, _, err = self.run_tool("--family", "Qwen", "--model",
                                     "Qwen/Qwen2.5-1.5B-Instruct",
                                     "--workload", "code")
        self.assertEqual(code, 1)
        self.assertIn("streaming", err)
        self.assertUnchanged()

    def test_partial_flags_are_refused_rather_than_half_prompted(self):
        code, _, err = self.run_tool("--family", "GLM")
        self.assertEqual(code, 1)
        self.assertIn("--workload", err)
        self.assertUnchanged()

    def test_a_missing_conffile_is_refused_naming_the_package(self):
        os.unlink(self.conf)
        code, _, err = self.run_tool()
        self.assertEqual(code, 1)
        self.assertIn(self.conf, err)

    def test_no_answer_on_stdin_points_at_the_flags(self):
        code, _, err = self.run_tool()
        self.assertEqual(code, 1)
        self.assertIn("--family", err)
        self.assertUnchanged()


class Unattended(Configurator):
    def test_the_flag_path_never_prompts_with_stdin_closed(self):
        # run_tool with no answers makes input() raise EOFError, so a prompt
        # would turn into a refusal.
        code, out, err = self.run_tool("--family", "GLM", "--model",
                                       "GLM Edge 1.5B Chat", "--workload", "general")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.values()["TND_SAMPLING_PROFILE"], "general")
        self.assertEqual(self.values()["TND_MODEL"], "THUDM/glm-edge-1.5b-chat")
        # Three flags are consent. Asking anyway would be a question nobody is
        # there to answer, and EOFError would turn it into a refusal.
        self.assertNotIn(CONSENT_TITLE, out)


class Skipping(Configurator):
    """Declining, and aborting partway. Both write nothing and both succeed.

    Ctrl-C and a closed stdin already ended the tool without writing, but both
    exit 1 and neither is visible on screen. These are the routes an operator
    can see and choose.
    """

    def test_declining_writes_nothing_and_succeeds(self):
        code, out, err = self.run_tool(answers=["2"])
        self.assertEqual(code, 0, err)
        self.assertIn(SKIP_NOTICE, out)
        self.assertUnchanged()
        self.assertNoTempFileLeft()

    def test_declining_never_reads_the_registry(self):
        # Both halves in one test. Declining on a box whose registry is missing
        # must succeed; saying yes on the same box must refuse and name the
        # path. Without the second half the first would pass even if the
        # question were asked after the registry was read and found intact.
        missing = os.path.join(self.tmp, "gone.yaml")
        with mock.patch.dict(os.environ, {"TND_SAMPLING_PROFILES": missing}):
            code, out, err = self.run_tool(answers=["2"])
            self.assertEqual(code, 0, err)
            self.assertIn(SKIP_NOTICE, out)
            self.assertUnchanged()

            code, _, err = self.run_tool(answers=["1"])
        self.assertEqual(code, 1)
        self.assertIn(missing, err)
        self.assertUnchanged()

    def test_abort_at_the_family_menu(self):
        code, out, err = self.run_tool(answers=["1", "0"])
        self.assertEqual(code, 0, err)
        self.assertIn(SKIP_NOTICE, out)
        self.assertUnchanged()

    def test_abort_at_the_model_menu(self):
        code, out, err = self.run_tool(answers=["1", "1", "0"])
        self.assertEqual(code, 0, err)
        self.assertIn(SKIP_NOTICE, out)
        self.assertUnchanged()

    def test_abort_at_the_workload_menu(self):
        code, out, err = self.run_tool(answers=["1", "1", "1", "0"])
        self.assertEqual(code, 0, err)
        self.assertIn(SKIP_NOTICE, out)
        self.assertUnchanged()

    def test_every_model_menu_offers_abort_and_the_consent_prompt_does_not(self):
        # The whole Yes path, so all three menus are printed.
        code, out, err = self.run_tool(answers=["1", "1", "1", "1"])
        self.assertEqual(code, 0, err)
        self.assertIn(CONSENT_TITLE, out)
        self.assertEqual(out.count(ABORT_LINE), 3)
        # The consent question comes first and carries no abort line of its own,
        # so nothing before the first menu may mention one.
        self.assertNotIn(ABORT_LINE, out[:out.index("Model family:")])

    def test_zero_is_not_an_answer_to_the_consent_question(self):
        # Two ways out of one question invites the reading that they differ.
        code, out, err = self.run_tool(answers=["0", "3", "2"])
        self.assertEqual(code, 0, err)
        self.assertIn("between 1 and 2", err)
        self.assertIn(SKIP_NOTICE, out)
        self.assertUnchanged()

    def test_reconfigure_is_not_asked_for_consent(self):
        # Typing --reconfigure is consent. The family menu opens directly.
        self.write_conf(CONFFILE_BODY + "TND_SAMPLING_PROFILE=code\n")
        code, out, err = self.run_tool("--reconfigure", answers=["1", "1", "2"])
        self.assertEqual(code, 0, err)
        self.assertNotIn(CONSENT_TITLE, out)
        self.assertEqual(self.values()["TND_SAMPLING_PROFILE"], "general")
        self.assertEqual(self.values()["TND_MODEL"], "THUDM/glm-edge-1.5b-chat")


class Hint(Configurator):
    """`--print-hint`: what an install prints, decided by the shipped bytes.

    The postinst runs this and throws its exit status away, so three properties
    matter. It answers from the registry the package carries and from nothing
    else -- an inherited TND_SAMPLING_PROFILES must not be able to change what
    an install says. It stays silent unless there is a real choice to offer,
    which for today's empty registry means saying nothing at all. And no
    failure of its own -- an old package, an unreadable file, no PyYAML --
    turns into output during an install.
    """

    def setUp(self):
        super().setUp()
        self.sp = cfg._resolver()

    def bundle(self, doc):
        """Make the *bundled* registry, not the fixture seam, say this."""
        path = os.path.join(self.tmp, "bundled.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(doc, f)
        return self.bundle_path(path)

    def bundle_path(self, path):
        patch = mock.patch.object(self.sp, "BUNDLED_REGISTRY", path)
        patch.start()
        self.addCleanup(patch.stop)
        return path

    def assertSilent(self, code, out, err):
        self.assertEqual(code, 0)
        self.assertEqual(out, "")
        self.assertEqual(err, "")

    def test_the_registry_the_package_ships_advertises_its_family(self):
        # This is the line a client sees at the end of `apt install`, and the
        # postinst reads it back to decide whether to ask anything at all.
        env = dict(os.environ)
        env.pop("TND_SAMPLING_PROFILES", None)
        with mock.patch.dict(os.environ, env, clear=True):
            code, out, err = self.run_tool("--print-hint")
        self.assertEqual(code, 0, err)
        self.assertIn("Qwen", out)
        self.assertIn("tnd-configure", out)

    def test_the_fixture_seam_cannot_change_what_an_install_prints(self):
        # setUp points TND_SAMPLING_PROFILES at a registry whose families are
        # GLM and Qwen. The hint reads the bundled file explicitly, so GLM must
        # not appear -- a test seam that could reach into a real install would
        # be a worse bug than the coverage it buys.
        self.assertIn("TND_SAMPLING_PROFILES", os.environ)
        code, out, err = self.run_tool("--print-hint")
        self.assertEqual(code, 0, err)
        self.assertNotIn("GLM", out)

    def test_a_bundled_registry_with_approved_entries_prints_the_hint(self):
        self.bundle(_registry())
        code, out, err = self.run_tool("--print-hint")
        self.assertEqual(code, 0, err)
        self.assertIn("tnd-configure", out)
        self.assertIn("GLM", out)
        self.assertIn("Qwen", out)

    def test_a_candidate_only_bundled_registry_is_silent(self):
        # Same predicate as the menus: nothing unapproved is ever advertised.
        self.bundle(_registry(approval="candidate"))
        code, out, err = self.run_tool("--print-hint")
        self.assertSilent(code, out, err)

    def test_the_hint_reads_no_stdin_and_writes_no_conffile(self):
        # run_tool with no answers makes input() raise, so a prompt would fail
        # the run rather than hang a dpkg install waiting on a tty.
        self.bundle(_registry())
        code, out, err = self.run_tool("--print-hint")
        self.assertEqual(code, 0, err)
        self.assertIn("tnd-configure", out)
        self.assertUnchanged()

    def test_an_unreadable_bundled_registry_is_silent(self):
        self.bundle_path(os.path.join(self.tmp, "gone.yaml"))
        code, out, err = self.run_tool("--print-hint")
        self.assertSilent(code, out, err)

    def test_a_package_without_the_registry_module_is_silent(self):
        # postinst runs under `set -e`. An upgrade from a package predating the
        # registry must print nothing here, not a refusal.
        with mock.patch.object(cfg, "_import_resolver",
                               side_effect=ModuleNotFoundError(
                                   "No module named 'tnd.sampling_profiles'")):
            code, out, err = self.run_tool("--print-hint")
        self.assertSilent(code, out, err)

    def test_the_hint_needs_neither_root_nor_a_conffile(self):
        # It runs ahead of every check in _run. postinst is root and the
        # conffile is installed by then, but the hint depends on neither, so
        # the order cannot silently become load-bearing.
        self.bundle(_registry())
        os.unlink(self.conf)
        with mock.patch("os.geteuid", return_value=1000):
            code, out, err = self.run_tool("--print-hint")
        self.assertEqual(code, 0, err)
        self.assertIn("tnd-configure", out)


class Contract(unittest.TestCase):
    def test_the_packaged_model_matches_the_shipped_conffile(self):
        # The predicate compares TND_MODEL against a string held here, because
        # dpkg keeps no pristine copy of a conffile on disk. This is what stops
        # the two drifting apart.
        shipped = cfg._read_conf(SHIPPED_CONF)
        self.assertEqual(shipped["TND_MODEL"], cfg.PACKAGED_MODEL)

    def test_the_resolver_loads_without_the_engine_or_numpy(self):
        # Right after `apt install` the box need not have numpy yet, and
        # `import tnd.sampling_profiles` would pull it in through the package
        # __init__. Checked in a fresh interpreter because this one has already
        # imported tnd for other tests.
        code = (
            "import importlib.util, sys;"
            "loader=importlib.machinery.SourceFileLoader('c', %r);"
            "spec=importlib.util.spec_from_loader('c', loader);"
            "m=importlib.util.module_from_spec(spec); loader.exec_module(m);"
            "sp=m._resolver();"
            "assert sp.PROFILE_NAMES;"
            "assert 'tnd' not in sys.modules, 'left a half-built tnd behind';"
            "assert 'numpy' not in sys.modules, 'pulled in numpy';"
            "assert 'tnd.engine' not in sys.modules, 'pulled in the engine';"
            "print('ok')" % SCRIPT
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(REPO, "python")
        done = subprocess.run([sys.executable, "-c", "import importlib.machinery;" + code],
                              capture_output=True, text=True, env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("ok", done.stdout)


if __name__ == "__main__":
    unittest.main()
