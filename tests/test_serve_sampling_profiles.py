"""The registry that says which sampling values a checkpoint was approved with.

Three things are pinned here. The key includes the revision, so values approved
against one commit never travel to another. Nothing unapproved is ever served —
a `candidate` entry loads, stays out of the menus, and fails loudly when asked
for by name. And a file that does not match the schema raises rather than
degrading to an empty registry, because a silently empty registry looks exactly
like a correctly configured box that happens to have no profiles.
"""
import ast
import copy
import importlib.util
import json
import os
import sys
import types
import tempfile
import unittest
from unittest import mock

import yaml

from tnd.generation_config import GENERATION_CONFIG_KEYS, HF_NEUTRAL_DEFAULTS

# One test composes the registry's values over a REAL checkpoint read, which
# normalises through transformers. Without the library that read returns
# UNREADABLE and the test fails for a reason unrelated to the registry. Every
# other test here builds its inputs itself and needs no library.
_HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
_NO_TRANSFORMERS = "transformers is not installed; the checkpoint half cannot be read"
from tnd.sampling_profiles import (
    BUNDLED_REGISTRY,
    ENCODER_ARCHITECTURES,
    PROFILE_NAMES,
    REGISTRY_ENV,
    RegistryError,
    UnknownProfile,
    load_registry,
    merge,
    resolve,
    selectable,
)

SHA_A = "a" * 40
SHA_B = "b" * 40


def _profile(**over):
    prof = {
        "values": {"temperature": 0.2},
        "source": "vendor_guidance",
        "source_ref": "https://example.invalid/guidance",
        "approval": "approved_to_ship",
        "approval_basis": "owner_approval",
    }
    prof.update(over)
    return prof


def _entry(**over):
    entry = {
        "family": "Qwen",
        "model": "Qwen2.5 1.5B Instruct",
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": SHA_A,
        "architecture": "Qwen2ForCausalLM",
        "limitations": [],
        "profiles": {"code": _profile()},
    }
    entry.update(over)
    return entry


class Registry(unittest.TestCase):
    """A registry written to a temp file and read back through load_registry."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def write(self, body, name="registry.yaml"):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(body if isinstance(body, str) else yaml.safe_dump(body))
        return path

    def load(self, entries=None, version="0", **top):
        doc = {"registry_version": version, "entries": entries or [_entry()]}
        doc.update(top)
        return load_registry(self.write(doc))

    def assertRefuses(self, entries, fragment):
        with self.assertRaises(RegistryError) as ctx:
            self.load(entries)
        self.assertIn(fragment, str(ctx.exception))


class Resolving(Registry):
    def test_known_combination_serves_its_values(self):
        reg = self.load()
        self.assertEqual(
            resolve(reg, "Qwen/Qwen2.5-1.5B-Instruct", SHA_A, "code"),
            {"temperature": 0.2},
        )

    def test_a_different_revision_of_the_same_model_does_not_resolve(self):
        # The whole point of pinning: an approval measured against one commit
        # says nothing about what `main` holds today.
        reg = self.load()
        with self.assertRaises(UnknownProfile) as ctx:
            resolve(reg, "Qwen/Qwen2.5-1.5B-Instruct", SHA_B, "code")
        self.assertIn(SHA_A, str(ctx.exception))

    def test_missing_profile_names_the_ones_that_exist(self):
        reg = self.load()
        with self.assertRaises(UnknownProfile) as ctx:
            resolve(reg, "Qwen/Qwen2.5-1.5B-Instruct", SHA_A, "general")
        self.assertIn("code", str(ctx.exception))

    def test_missing_model_names_the_ones_that_exist(self):
        reg = self.load()
        with self.assertRaises(UnknownProfile) as ctx:
            resolve(reg, "meta-llama/Llama-3-8B", SHA_A, "code")
        self.assertIn("Qwen/Qwen2.5-1.5B-Instruct", str(ctx.exception))

    def test_a_candidate_profile_is_never_served(self):
        reg = self.load([_entry(profiles={"code": _profile(
            approval="candidate", approval_basis=None)})])
        with self.assertRaises(UnknownProfile) as ctx:
            resolve(reg, "Qwen/Qwen2.5-1.5B-Instruct", SHA_A, "code")
        self.assertIn("candidate", str(ctx.exception))

    def test_a_workload_outside_the_vocabulary_is_refused(self):
        reg = self.load()
        with self.assertRaises(UnknownProfile):
            resolve(reg, "Qwen/Qwen2.5-1.5B-Instruct", SHA_A, "media")

    def test_no_revision_refuses_rather_than_guessing(self):
        # The registry key includes the commit, so "the profile for this model"
        # is not a question the registry can answer.
        reg = self.load()
        for revision in (None, ""):
            with self.assertRaises(UnknownProfile) as ctx:
                resolve(reg, "Qwen/Qwen2.5-1.5B-Instruct", revision, "code")
            self.assertIn("--model-revision", str(ctx.exception))

    def test_an_encoder_entry_is_not_served_even_when_approved(self):
        reg = self.load([_entry(architecture="BertModel")])
        with self.assertRaises(UnknownProfile) as ctx:
            resolve(reg, "Qwen/Qwen2.5-1.5B-Instruct", SHA_A, "code")
        self.assertIn("encoder", str(ctx.exception))

    def test_resolved_values_are_a_copy(self):
        reg = self.load()
        got = resolve(reg, "Qwen/Qwen2.5-1.5B-Instruct", SHA_A, "code")
        got["temperature"] = 99.0
        self.assertEqual(
            resolve(reg, "Qwen/Qwen2.5-1.5B-Instruct", SHA_A, "code"),
            {"temperature": 0.2},
        )


class Selectable(Registry):
    def test_an_encoder_is_excluded(self):
        reg = self.load([_entry(architecture="BertModel")])
        self.assertEqual(selectable(reg), [])

    def test_an_eligible_entry_with_only_candidates_loads_but_is_not_offered(self):
        reg = self.load([_entry(profiles={"code": _profile(
            approval="candidate", approval_basis=None)})])
        self.assertEqual(reg["entries"][0]["model_id"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(selectable(reg), [])

    def test_only_approved_profiles_reach_the_menu(self):
        # A menu built from the raw entry would offer `general` and then fail at
        # launch; the predicate trims it here so the two cannot drift.
        reg = self.load([_entry(profiles={
            "code": _profile(),
            "general": _profile(approval="candidate", approval_basis=None),
        })])
        offered = selectable(reg)
        self.assertEqual(len(offered), 1)
        self.assertEqual(sorted(offered[0]["profiles"]), ["code"])

    def test_trimming_does_not_mutate_the_registry(self):
        reg = self.load([_entry(profiles={
            "code": _profile(),
            "general": _profile(approval="candidate", approval_basis=None),
        })])
        selectable(reg)
        self.assertEqual(sorted(reg["entries"][0]["profiles"]), ["code", "general"])

    def test_every_excluded_encoder_is_a_real_architecture(self):
        # The exclusion list is written out by name; this catches it drifting
        # away from the model registry it is subtracting from.
        from tnd.models import SUPPORTED_ARCHITECTURES

        for arch in ENCODER_ARCHITECTURES:
            self.assertIn(arch, SUPPORTED_ARCHITECTURES)

    def test_every_encoder_in_the_registry_is_excluded(self):
        # The converse, which the assertion above cannot see: an encoder ADDED
        # to the model registry is offered a sampling profile until someone
        # remembers to edit the tuple. Every encoder the registry carries is
        # loaded by TndBertModel, so the set is derivable -- and comparing the
        # derived set to the written one is what makes the written one honest.
        from tnd.models import _MODEL_REGISTRY

        derived = {
            arch for arch, (_, cls) in _MODEL_REGISTRY.items()
            if cls == "TndBertModel"
        }
        self.assertEqual(derived, set(ENCODER_ARCHITECTURES))


class Schema(Registry):
    def test_approved_without_a_basis_is_refused(self):
        self.assertRefuses(
            [_entry(profiles={"code": _profile(approval_basis=None)})],
            "approval_basis",
        )

    def test_a_candidate_carrying_a_basis_is_refused(self):
        # Nothing has been approved, so there is no basis to record.
        self.assertRefuses(
            [_entry(profiles={"code": _profile(approval="candidate")})],
            "approval_basis",
        )

    def test_an_unknown_basis_is_refused(self):
        self.assertRefuses(
            [_entry(profiles={"code": _profile(approval_basis="looks_fine")})],
            "approval_basis",
        )

    def test_an_unknown_source_is_refused(self):
        self.assertRefuses(
            [_entry(profiles={"code": _profile(source="a colleague said so")})],
            "source",
        )

    def test_an_empty_source_ref_is_refused(self):
        self.assertRefuses(
            [_entry(profiles={"code": _profile(source_ref="")})], "source_ref",
        )

    def test_limitations_is_required_and_may_be_empty(self):
        entry = _entry()
        del entry["limitations"]
        self.assertRefuses([entry], "limitations")
        self.load([_entry(limitations=[])])

    def test_profiles_is_required_and_may_be_empty(self):
        entry = _entry()
        del entry["profiles"]
        self.assertRefuses([entry], "profiles")
        self.load([_entry(profiles={})])

    def test_an_empty_values_map_is_refused(self):
        self.assertRefuses([_entry(profiles={"code": _profile(values={})})], "values")

    def test_a_scalar_outside_the_allowlist_is_refused(self):
        self.assertRefuses(
            [_entry(profiles={"code": _profile(
                values={"frequency_penalty": 0.5})})],
            "frequency_penalty",
        )

    def test_an_unknown_architecture_is_refused(self):
        self.assertRefuses([_entry(architecture="MambaForCausalLM")], "architecture")

    def test_a_duplicate_model_and_revision_is_refused(self):
        self.assertRefuses([_entry(), _entry(family="Qwen2")], "duplicate")

    def test_the_same_model_at_two_revisions_is_fine(self):
        reg = self.load([_entry(), _entry(revision=SHA_B)])
        self.assertEqual(len(reg["entries"]), 2)

    def test_a_revision_that_is_not_a_sha_is_refused(self):
        for revision in ("main", "A" * 40, "a" * 39, "v1.0"):
            self.assertRefuses([_entry(revision=revision)], "revision")

    def test_a_value_out_of_range_is_refused(self):
        for values in ({"temperature": -1.0}, {"top_p": 0.0}, {"top_k": 0},
                       {"min_p": 2.0}, {"repetition_penalty": 0.0}):
            self.assertRefuses(
                [_entry(profiles={"code": _profile(values=values)})], "range",
            )

    def test_a_null_or_boolean_value_is_refused(self):
        # `isinstance(True, int)` is True, so a bool passes every numeric range
        # check unless it is rejected first.
        for values in ({"temperature": None}, {"temperature": True},
                       {"top_k": True}, {"top_p": "0.9"}):
            self.assertRefuses(
                [_entry(profiles={"code": _profile(values=values)})], "range",
            )

    def test_the_ranges_are_the_checkpoint_loader_ranges(self):
        # One table, two policies: there a bad value is dropped, here it raises.
        # top_k == -1 means "off" and temperature has no upper bound.
        self.load([_entry(profiles={"code": _profile(
            values={"top_k": -1, "temperature": 12.0})})])

    def test_an_unknown_top_level_key_is_refused(self):
        path = self.write({"registry_version": "0", "entries": [], "entrys": []})
        with self.assertRaises(RegistryError) as ctx:
            load_registry(path)
        self.assertIn("entrys", str(ctx.exception))

    def test_an_unknown_entry_key_is_refused(self):
        entry = _entry()
        entry["revison"] = SHA_B
        self.assertRefuses([entry], "revison")

    def test_an_unknown_profile_key_is_refused(self):
        prof = _profile()
        prof["aproval"] = "approved_to_ship"
        self.assertRefuses([_entry(profiles={"code": prof})], "aproval")

    def test_a_typo_beside_a_valid_key_is_refused(self):
        # The required-field checks catch a misspelt *required* key, because the
        # correct one is then missing. They cannot catch one added beside the
        # valid keys — here on a candidate, where `approval_basis` is
        # legitimately absent, so nothing else would notice.
        prof = _profile(approval="candidate", approval_basis=None)
        prof.pop("approval_basis")
        prof["approval_bassis"] = "owner_approval"
        self.assertRefuses([_entry(profiles={"code": prof})], "approval_bassis")

    def test_a_mixed_type_unknown_key_still_raises_registry_error(self):
        # YAML keys need not be strings. Sorting `7` beside `"entrys"` raises
        # TypeError, which would escape the contract that a malformed file
        # yields RegistryError.
        path = self.write("registry_version: '0'\nentries: []\n7: x\nentrys: []\n")
        with self.assertRaises(RegistryError) as ctx:
            load_registry(path)
        message = str(ctx.exception)
        self.assertIn("7", message)
        self.assertIn("entrys", message)

    def test_a_non_string_key_alone_is_refused(self):
        path = self.write("registry_version: '0'\nentries: []\n7: x\n")
        with self.assertRaises(RegistryError):
            load_registry(path)

    def test_the_unknown_key_message_names_what_is_allowed(self):
        entry = _entry()
        entry["notes"] = "free text"
        with self.assertRaises(RegistryError) as ctx:
            self.load([entry])
        message = str(ctx.exception)
        self.assertIn("notes", message)
        self.assertIn("limitations", message)

    def test_an_unknown_workload_name_is_refused(self):
        self.assertRefuses([_entry(profiles={"media": _profile()})], "media")

    def test_a_missing_required_field_is_refused(self):
        for field in ("family", "model", "model_id", "architecture"):
            entry = _entry()
            del entry[field]
            self.assertRefuses([entry], field)

    def test_the_offending_entry_is_named(self):
        self.assertRefuses(
            [_entry(), _entry(revision=SHA_B, architecture="MambaForCausalLM")],
            "entry 1 (Qwen/Qwen2.5-1.5B-Instruct)",
        )

    def test_an_unknown_registry_version_is_refused_not_ignored(self):
        with self.assertRaises(RegistryError) as ctx:
            self.load(version="7")
        self.assertIn("registry_version", str(ctx.exception))


class Loading(Registry):
    def test_a_missing_file_raises_with_the_path(self):
        missing = os.path.join(self.tmp, "absent.yaml")
        with self.assertRaises(RegistryError) as ctx:
            load_registry(missing)
        self.assertIn(missing, str(ctx.exception))

    def test_malformed_yaml_raises_with_the_path(self):
        path = self.write("entries: [\nregistry_version: '0'\n")
        with self.assertRaises(RegistryError) as ctx:
            load_registry(path)
        self.assertIn(path, str(ctx.exception))

    def test_a_document_that_is_a_list_is_refused(self):
        # Otherwise the first `.get` raises AttributeError somewhere unrelated.
        path = self.write("- registry_version: '0'\n")
        with self.assertRaises(RegistryError) as ctx:
            load_registry(path)
        self.assertIn("mapping", str(ctx.exception))

    def test_entries_must_be_a_list(self):
        path = self.write({"registry_version": "0", "entries": {}})
        with self.assertRaises(RegistryError) as ctx:
            load_registry(path)
        self.assertIn("entries", str(ctx.exception))

    def test_the_env_seam_is_used_when_no_path_is_given(self):
        path = self.write({"registry_version": "0", "entries": [_entry()]})
        with mock.patch.dict(os.environ, {REGISTRY_ENV: path}):
            self.assertEqual(len(load_registry()["entries"]), 1)

    def test_an_explicit_path_beats_the_env_seam(self):
        # The postinst hint must read the shipped file whatever the environment
        # says, or a test seam could change what an install prints.
        fixture = self.write({"registry_version": "0", "entries": [_entry()]})
        with mock.patch.dict(os.environ, {REGISTRY_ENV: fixture}):
            loaded = load_registry(BUNDLED_REGISTRY)["entries"]
        # The fixture carries the 1.5B and only the 1.5B; the shipped file
        # carries the 7B and never that one, so the read that happened is
        # decidable from the result whatever else the shipped file grows.
        model_ids = [e["model_id"] for e in loaded]
        self.assertIn("Qwen/Qwen2.5-7B-Instruct", model_ids)
        self.assertNotIn("Qwen/Qwen2.5-1.5B-Instruct", model_ids)

    def test_a_python_tag_in_the_file_is_refused(self):
        # The registry is an operator-editable file on a client box: parsing it
        # must not be able to construct Python objects.
        # The payload is chosen so that an unsafe loader would produce a
        # *valid* registry: a tag that merely fails the schema afterwards would
        # let this pass while still having constructed the object.
        path = self.write(
            "registry_version: '0'\n"
            "entries: !!python/object/apply:builtins.list [[]]\n"
        )
        with self.assertRaises(RegistryError):
            load_registry(path)

    def test_a_missing_yaml_names_both_install_commands(self):
        # The import is lazy, so this is the error a box without PyYAML sees the
        # moment it asks for a profile — and it must never fall through to the
        # protocol defaults instead.
        with mock.patch.dict(sys.modules, {"yaml": None}):
            with self.assertRaises(RegistryError) as ctx:
                load_registry(BUNDLED_REGISTRY)
        message = str(ctx.exception)
        self.assertIn("python3-yaml", message)
        self.assertIn("pip install pyyaml", message)


class LazyYamlImportInAFreshInterpreter(unittest.TestCase):
    """The lazy `yaml` import, proven where it can actually be proven.

    `test_a_missing_yaml_names_both_install_commands` patches `sys.modules` in a
    process that has already imported yaml at module scope, so it exercises the
    error message but cannot show that importing this module works without
    PyYAML at all. That needs an interpreter where the name was never
    importable, which means a subprocess.

    What this pins is a boundary, not an operational promise: `tnd.serve` cannot
    start without PyYAML regardless, because `transformers` reaches
    `huggingface_hub.utils._fixes` and imports yaml unconditionally. The
    guarantee is that a missing PyYAML arrives as a RegistryError naming the
    install command, at the moment a profile is requested, and never as a
    traceback out of an import.
    """

    SOURCE = """
import sys
from importlib.abc import MetaPathFinder


class Blocker(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "yaml" or fullname.startswith("yaml."):
            raise ImportError("yaml is unavailable in this interpreter")
        return None


sys.meta_path.insert(0, Blocker())

import tnd.sampling_profiles as sp

assert "yaml" not in sys.modules, "importing the module pulled yaml in"

try:
    sp.load_registry(sys.argv[1])
except sp.RegistryError as exc:
    message = str(exc)
    assert "python3-yaml" in message, message
    assert "pip install pyyaml" in message, message
    print("OK")
else:
    raise AssertionError("load_registry returned with yaml blocked")
"""

    def test_module_imports_and_load_registry_raises_a_named_error(self):
        import subprocess

        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
        proc = subprocess.run(
            [sys.executable, "-c", self.SOURCE, BUNDLED_REGISTRY],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        self.assertIn("OK", proc.stdout)


class Bundled:
    """Reading the file the package ships. Mixed into a TestCase, never run alone."""

    SHIPPED_MODEL = "Qwen/Qwen2.5-7B-Instruct"
    SHIPPED_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"

    def registry(self):
        return load_registry(BUNDLED_REGISTRY)

    def entry(self, model_id):
        """The shipped entry for one model, found by name rather than by index.

        Position is not part of the schema, and the file now carries more than
        one entry, so an assertion keyed on `entries[0]` would start describing
        whichever entry happened to be written first.
        """
        match = [e for e in self.registry()["entries"] if e["model_id"] == model_id]
        self.assertEqual(len(match), 1, f"{model_id} is not shipped exactly once")
        return match[0]


class BundledRegistry(Bundled, unittest.TestCase):
    """What the package ships, asserted value by value.

    These are the bytes a client installs, so the assertions name the exact
    checkpoint, commit and scalars rather than asking whether the file parses.
    """

    def test_it_ships_exactly_the_proven_entries_and_both_workloads(self):
        # The file carries six entries; the two whose exact revision was shown to
        # load, decode and serve are offered. The count that matters is the
        # offered one — a candidate is meant to be present and invisible at the
        # same time. Both workloads on both models is the point of the menu.
        offered = selectable(self.registry())
        self.assertEqual(
            {e["model_id"] for e in offered},
            {self.SHIPPED_MODEL, "Qwen/Qwen2.5-Coder-7B-Instruct"},
        )
        for entry in offered:
            self.assertEqual(
                sorted(entry["profiles"]), ["code", "general"], entry["model_id"]
            )

    def test_exactly_these_four_profiles_in_the_whole_file_are_approved(self):
        approved = sorted(
            (entry["model_id"], name)
            for entry in self.registry()["entries"]
            for name, prof in entry["profiles"].items()
            if prof["approval"] == "approved_to_ship"
        )
        self.assertEqual(approved, [
            (self.SHIPPED_MODEL, "code"),
            (self.SHIPPED_MODEL, "general"),
            ("Qwen/Qwen2.5-Coder-7B-Instruct", "code"),
            ("Qwen/Qwen2.5-Coder-7B-Instruct", "general"),
        ])

    def test_every_approved_profile_records_which_route_approved_it(self):
        # Nothing reaches a menu without an approval_basis, and the only route
        # taken so far is the owner's decision rather than evaluation evidence.
        for entry in selectable(self.registry()):
            for name, prof in entry["profiles"].items():
                self.assertEqual(
                    prof["approval_basis"], "owner_approval",
                    f"{entry['model_id']} {name}",
                )

    def test_the_code_profile_serves_the_approved_scalars(self):
        self.assertEqual(
            resolve(self.registry(), self.SHIPPED_MODEL, self.SHIPPED_REVISION, "code"),
            {"temperature": 0.2, "top_k": 20, "top_p": 0.8},
        )

    def test_the_profile_leaves_the_checkpoints_repetition_penalty_alone(self):
        # The entry names no repetition_penalty, so the 1.05 this checkpoint
        # ships in its own generation_config.json must survive the merge. An
        # entry that named it would force it instead.
        profile = resolve(
            self.registry(), self.SHIPPED_MODEL, self.SHIPPED_REVISION, "code"
        )
        merged = merge(
            profile,
            {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05},
        )
        self.assertEqual(merged["repetition_penalty"], 1.05)
        self.assertEqual(merged["temperature"], 0.2)

    def test_the_approval_is_the_owners_and_the_file_says_so(self):
        # Owner approval, not evaluation evidence. The limitation is shipped
        # beside the values so an operator reading the registry sees the same
        # caveat as a reader of the approval record.
        entry = self.entry(self.SHIPPED_MODEL)
        profile = entry["profiles"]["code"]
        self.assertEqual(profile["approval"], "approved_to_ship")
        self.assertEqual(profile["approval_basis"], "owner_approval")
        self.assertEqual(profile["source"], "owner_prepared_config")
        # The file ships in the public tree, so the reference stands alone: no private docs/ path.
        self.assertIn("owner", profile["source_ref"])
        self.assertIn("0.7 to 0.2", profile["source_ref"])
        self.assertNotIn("docs/", profile["source_ref"])
        self.assertTrue(
            any("not a measurement" in text for text in entry["limitations"]),
            entry["limitations"],
        )

    def test_it_resolves_nothing_it_was_not_approved_for(self):
        # The 1.5B the conffile ships is not in the registry. On the entry that
        # is, `general` is present but unapproved and `streaming` is absent
        # entirely — neither resolves, for different reasons.
        reg = self.registry()
        for name in PROFILE_NAMES:
            with self.assertRaises(UnknownProfile):
                resolve(reg, "Qwen/Qwen2.5-1.5B-Instruct", SHA_A, name)
        with self.assertRaises(UnknownProfile) as ctx:
            resolve(reg, self.SHIPPED_MODEL, self.SHIPPED_REVISION, "streaming")
        self.assertIn("streaming", str(ctx.exception))

    def test_the_general_row_serves_the_checkpoints_own_values(self):
        # `code` is the owner's temperature, `general` is the checkpoint's. That
        # one scalar is the whole difference between the two menu answers on this
        # model, and it is why both are worth offering here.
        profile = self.entry(self.SHIPPED_MODEL)["profiles"]["general"]
        self.assertEqual(profile["source"], "checkpoint_generation_config")
        self.assertIn(self.SHIPPED_REVISION, profile["source_ref"])
        self.assertTrue(profile["source_ref"].endswith("/generation_config.json"))
        self.assertEqual(
            resolve(
                self.registry(), self.SHIPPED_MODEL, self.SHIPPED_REVISION, "general"
            ),
            {"temperature": 0.7, "top_k": 20, "top_p": 0.8},
        )
        self.assertNotEqual(
            resolve(self.registry(), self.SHIPPED_MODEL, self.SHIPPED_REVISION, "code")[
                "temperature"
            ],
            0.7,
        )

    def test_another_commit_of_the_same_model_is_not_approved(self):
        # An approval is against a commit. Applying it to whatever `main` holds
        # today would be a different claim.
        with self.assertRaises(UnknownProfile):
            resolve(self.registry(), self.SHIPPED_MODEL, SHA_A, "code")


# The entries that ship with no approved profile, named here so a test failure
# says which checkpoint moved rather than "an entry changed". Each revision is
# the commit whose generation_config.json the values were read from.
# Every model the file ships, and the exact commit each entry pins. Promotion
# moves a model between EXPOSED and CANDIDATES; its revision lives here either
# way, so a promotion never relocates a pinned commit to a different table.
REVISIONS = {
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "Qwen/Qwen2.5-Coder-7B-Instruct": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
    "Qwen/Qwen2.5-Coder-32B-Instruct": "381fc969f78efac66bc87ff7ddeadb7e73c218a7",
    "zai-org/GLM-5.2": "b4734de4facf877f85769a911abafc5283eab3d9",
    "zai-org/GLM-5.2-FP8": "ba978f7d347eaf65d22f1a86833408afdb953541",
    "deepseek-ai/DeepSeek-V3.1": "c0781d039fb7a1ba2abc4add0bdc293e92d2b8db",
}

# The models whose exact revision was shown to load, decode and serve, so both
# their workloads reach a menu.
EXPOSED = ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-Coder-7B-Instruct")

CANDIDATES = {
    "Qwen/Qwen2.5-Coder-32B-Instruct": "381fc969f78efac66bc87ff7ddeadb7e73c218a7",
    "zai-org/GLM-5.2": "b4734de4facf877f85769a911abafc5283eab3d9",
    "zai-org/GLM-5.2-FP8": "ba978f7d347eaf65d22f1a86833408afdb953541",
    "deepseek-ai/DeepSeek-V3.1": "c0781d039fb7a1ba2abc4add0bdc293e92d2b8db",
}

# Family, architecture, and the exact scalars each candidate carries on BOTH
# workloads. A checkpoint authors one set of sampling values, not one per
# workload, so `code` and `general` are identical on every entry here. The
# values are what the file authors once HF_NEUTRAL_DEFAULTS has been removed —
# which is why the GLM pair carries `top_p` alone: their `temperature: 1.0` is
# one of the neutral values.
CANDIDATE_SHAPE = {
    "Qwen/Qwen2.5-Coder-32B-Instruct": (
        "Qwen", "Qwen2ForCausalLM",
        {"temperature": 0.7, "top_k": 20, "top_p": 0.8},
    ),
    "zai-org/GLM-5.2": ("GLM", "GlmMoeDsaForCausalLM", {"top_p": 0.95}),
    "zai-org/GLM-5.2-FP8": ("GLM", "GlmMoeDsaForCausalLM", {"top_p": 0.95}),
    "deepseek-ai/DeepSeek-V3.1": (
        "DeepSeek", "DeepseekV3ForCausalLM",
        {"temperature": 0.6, "top_p": 0.95},
    ),
}

# The two whose own generation_config.json carries `temperature: 1.0`, which
# HF_NEUTRAL_DEFAULTS pins as "the file says nothing".
NEUTRAL_TEMPERATURE_CHECKPOINTS = ("zai-org/GLM-5.2", "zai-org/GLM-5.2-FP8")


class BundledCandidates(Bundled, unittest.TestCase):
    """The entries that ship approved for nothing.

    A candidate enables no runtime path. It carries provenance and nothing else:
    the exact commit its values were read from, recorded so that approving them
    later is an edit rather than a fresh investigation. It must therefore be
    simultaneously present in the file and absent from every path an operator can
    reach: the menus, the postinst hint, and `resolve`.
    """

    def test_every_candidate_ships_at_the_exact_identity_it_was_read_from(self):
        for model_id, revision in CANDIDATES.items():
            family, architecture, _ = CANDIDATE_SHAPE[model_id]
            entry = self.entry(model_id)
            self.assertEqual(entry["revision"], revision, model_id)
            self.assertEqual(entry["architecture"], architecture, model_id)
            self.assertEqual(entry["family"], family, model_id)

    def test_the_file_ships_these_six_entries_and_no_others(self):
        shipped = {e["model_id"] for e in self.registry()["entries"]}
        self.assertEqual(shipped, set(REVISIONS))
        self.assertEqual(set(EXPOSED) | set(CANDIDATES), set(REVISIONS))

    def test_each_candidate_carries_the_checkpoints_own_values_on_both_workloads(self):
        # Same values twice: the checkpoint authors one set, not one per
        # workload, so `code` and `general` cannot yet differ. The registry says
        # that rather than inventing a difference.
        for model_id, revision in CANDIDATES.items():
            _, _, values = CANDIDATE_SHAPE[model_id]
            profiles = self.entry(model_id)["profiles"]
            self.assertEqual(sorted(profiles), ["code", "general"], model_id)
            for name, prof in profiles.items():
                where = f"{model_id} {name}"
                self.assertEqual(prof["values"], values, where)
                self.assertEqual(prof["source"], "checkpoint_generation_config", where)
                self.assertEqual(prof["approval"], "candidate", where)
                self.assertNotIn("approval_basis", prof, where)
                self.assertIn(model_id, prof["source_ref"], where)
                self.assertIn(revision, prof["source_ref"], where)
                self.assertTrue(
                    prof["source_ref"].endswith("/generation_config.json"), where
                )

    def test_no_candidate_forces_a_value_its_checkpoint_did_not_author(self):
        # Every scalar in a candidate row must be one its own
        # generation_config.json wrote and that HF_NEUTRAL_DEFAULTS does not
        # pin as "the file says nothing". The GLM pair is the discriminating
        # case: both files carry `temperature: 1.0`, so naming it would force a
        # value nobody chose.
        for model_id in NEUTRAL_TEMPERATURE_CHECKPOINTS:
            for name, prof in self.entry(model_id)["profiles"].items():
                self.assertNotIn("temperature", prof["values"], f"{model_id} {name}")
        for key, neutral in HF_NEUTRAL_DEFAULTS.items():
            for model_id in CANDIDATES:
                for name, prof in self.entry(model_id)["profiles"].items():
                    self.assertNotEqual(
                        prof["values"].get(key), neutral, f"{model_id} {name} {key}"
                    )

    def test_the_candidates_are_offered_to_nobody(self):
        offered = {e["model_id"] for e in selectable(self.registry())}
        self.assertEqual(offered & set(CANDIDATES), set())

    def test_asking_for_a_candidate_by_name_fails_and_says_why(self):
        reg = self.registry()
        for model_id, revision in CANDIDATES.items():
            for name in PROFILE_NAMES:
                with self.assertRaises(UnknownProfile) as ctx:
                    resolve(reg, model_id, revision, name)
                if name in ("code", "general"):
                    self.assertIn("candidate", str(ctx.exception))

    def test_every_candidate_states_what_it_has_not_been_through(self):
        # The caveats travel with the values, so an operator reading the file
        # cannot mistake a checkpoint default for a tuned one.
        required = (
            "Checkpoint defaults only",
            "Not workload-tuned",
            "Not compared for quality or performance",
            "identical values",
        )
        for model_id in CANDIDATES:
            text = " ".join(self.entry(model_id)["limitations"])
            for phrase in required:
                self.assertIn(phrase, text, model_id)


# What each checkpoint's own generation_config.json authors, per the file at the
# pinned revision. `repetition_penalty` is here and in no profile: it is what the
# merge must leave to tier 3, and it is not the same number on every checkpoint.
CHECKPOINT_VALUES = {
    "Qwen/Qwen2.5-7B-Instruct": {
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05,
    },
    "Qwen/Qwen2.5-Coder-7B-Instruct": {
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1,
    },
    "Qwen/Qwen2.5-Coder-32B-Instruct": {
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05,
    },
}


class MergedShippedProfiles(Registry):
    """What a box actually serves: the shipped profile over the checkpoint's file.

    No profile in the file names `repetition_penalty`, so every one of these must
    come through from tier 3 — and the three Qwen checkpoints do not agree on it,
    which is what makes the assertion discriminating rather than decorative.

    These resolve through a temporary copy of the shipped file with one row
    promoted, because `resolve` refuses a candidate by design and most of these
    rows are candidates today. The promotion is the fixture, not the shipped
    state: `BundledCandidates` asserts the shipped file offers them to nobody.
    """

    def resolved(self, model_id, revision, profile):
        doc = copy.deepcopy(yaml.safe_load(open(BUNDLED_REGISTRY, encoding="utf-8")))
        for entry in doc["entries"]:
            if entry["model_id"] != model_id:
                continue
            prof = entry["profiles"][profile]
            if prof["approval"] != "approved_to_ship":
                prof["approval"] = "approved_to_ship"
                prof["approval_basis"] = "owner_approval"
        reg = load_registry(self.write(doc))
        return resolve(reg, model_id, revision, profile)

    def test_the_checkpoints_repetition_penalty_survives_every_profile(self):
        for model_id, checkpoint in CHECKPOINT_VALUES.items():
            revision = REVISIONS[model_id]
            for profile in ("code", "general"):
                merged = merge(
                    self.resolved(model_id, revision, profile), checkpoint
                )
                where = f"{model_id} {profile}"
                self.assertEqual(
                    merged["repetition_penalty"],
                    checkpoint["repetition_penalty"],
                    where,
                )

    def test_only_the_7b_code_profile_moves_the_temperature(self):
        # The one place `code` and `general` differ today. Everywhere else both
        # profiles are the checkpoint's own values, so the merge is a no-op and
        # the served temperature is the file's.
        seven_b = "Qwen/Qwen2.5-7B-Instruct"
        rev = REVISIONS[seven_b]
        self.assertEqual(
            merge(self.resolved(seven_b, rev, "code"), CHECKPOINT_VALUES[seven_b])[
                "temperature"
            ],
            0.2,
        )
        for model_id, checkpoint in CHECKPOINT_VALUES.items():
            revision = REVISIONS[model_id]
            merged = merge(self.resolved(model_id, revision, "general"), checkpoint)
            self.assertEqual(merged["temperature"], 0.7, model_id)


class BundledRegistryMutations(Registry):
    """Each assertion above, shown to have something it refuses.

    An assertion over a file nobody edits passes whatever it says. These mutate
    the shipped document and require the corresponding check to go red.
    """

    def mutated(self, edit):
        doc = copy.deepcopy(yaml.safe_load(open(BUNDLED_REGISTRY, encoding="utf-8")))
        by_id = {e["model_id"]: e for e in doc["entries"]}
        edit(by_id)
        return self.write(doc)

    def test_a_candidate_promoted_by_accident_becomes_offered(self):
        # Why the "one selectable entry" and "one approved profile" assertions
        # are not free: flip one word in the file and both change.
        def promote(by_id):
            prof = by_id["zai-org/GLM-5.2"]["profiles"]["code"]
            prof["approval"] = "approved_to_ship"
            prof["approval_basis"] = "owner_approval"

        reg = load_registry(self.mutated(promote))
        offered = [e["model_id"] for e in selectable(reg)]
        self.assertIn("zai-org/GLM-5.2", offered)
        self.assertEqual(
            resolve(reg, "zai-org/GLM-5.2", CANDIDATES["zai-org/GLM-5.2"], "code"),
            {"top_p": 0.95},
        )

    def test_flipping_approval_alone_makes_the_file_unloadable(self):
        # What the file's own comment tells a future approver: promotion takes
        # two fields. Changing `approval` and stopping there does not ship the
        # profile, it stops the box reading the registry at all.
        def half_promote(by_id):
            by_id["zai-org/GLM-5.2"]["profiles"]["code"]["approval"] = (
                "approved_to_ship"
            )

        with self.assertRaises(RegistryError) as ctx:
            load_registry(self.mutated(half_promote))
        self.assertIn("approval_basis", str(ctx.exception))

    def test_a_candidate_carrying_an_approval_basis_is_refused_at_load(self):
        def add_basis(by_id):
            by_id["zai-org/GLM-5.2"]["profiles"]["code"]["approval_basis"] = (
                "owner_approval"
            )

        with self.assertRaises(RegistryError) as ctx:
            load_registry(self.mutated(add_basis))
        self.assertIn("approval_basis", str(ctx.exception))

    def test_an_architecture_the_engine_cannot_load_is_refused(self):
        def wrong_arch(by_id):
            by_id["zai-org/GLM-5.2"]["architecture"] = "KimiK3ForConditionalGeneration"

        with self.assertRaises(RegistryError) as ctx:
            load_registry(self.mutated(wrong_arch))
        self.assertIn("KimiK3ForConditionalGeneration", str(ctx.exception))

    def test_a_revision_that_is_not_a_commit_is_refused(self):
        def branch_name(by_id):
            by_id["zai-org/GLM-5.2"]["revision"] = "main"

        with self.assertRaises(RegistryError) as ctx:
            load_registry(self.mutated(branch_name))
        self.assertIn("not a pin", str(ctx.exception))

    def test_a_wrong_revision_stops_the_entry_being_found(self):
        # A candidate promoted later must still be keyed to the commit its
        # values were read from, so a typo in the sha cannot silently widen it.
        def retype_sha(by_id):
            by_id["zai-org/GLM-5.2"]["revision"] = SHA_B

        reg = load_registry(self.mutated(retype_sha))
        with self.assertRaises(UnknownProfile) as ctx:
            resolve(reg, "zai-org/GLM-5.2", CANDIDATES["zai-org/GLM-5.2"], "code")
        self.assertIn(SHA_B, str(ctx.exception))

    def test_the_approved_qwen_profile_still_resolves_through_this_seam(self):
        # The mutation harness itself must not be what breaks a check: an
        # unmutated round-trip resolves exactly what the bundled file does.
        reg = load_registry(self.mutated(lambda by_id: None))
        self.assertEqual(
            resolve(
                reg,
                "Qwen/Qwen2.5-7B-Instruct",
                "a09a35458c702b33eeacc393d103063234e8bc28",
                "code",
            ),
            {"temperature": 0.2, "top_k": 20, "top_p": 0.8},
        )


class Merging(unittest.TestCase):
    def test_disjoint_keys_both_survive_in_the_bare_namespace(self):
        self.assertEqual(
            merge({"temperature": 0.2}, {"top_p": 0.9}),
            {"temperature": 0.2, "top_p": 0.9},
        )

    def test_the_profile_wins_over_the_checkpoint(self):
        self.assertEqual(
            merge({"temperature": 0.2}, {"temperature": 0.7}),
            {"temperature": 0.2},
        )

    def test_the_merged_keys_are_bare(self):
        # The launcher renames to `default_*` after this, once. Merging in the
        # server's namespace would emit kwargs it rejects.
        merged = merge({"temperature": 0.2}, {"top_k": 20})
        for key in merged:
            self.assertIn(key, GENERATION_CONFIG_KEYS)

    def test_neither_input_is_mutated(self):
        profile, checkpoint = {"temperature": 0.2}, {"temperature": 0.7}
        merge(profile, checkpoint)
        self.assertEqual(profile, {"temperature": 0.2})
        self.assertEqual(checkpoint, {"temperature": 0.7})


class Launcher(Registry):
    """The tier-2 merge as `python -m tnd.serve` performs it."""

    def args(self, **over):
        import argparse

        ns = argparse.Namespace(
            model="Qwen/Qwen2.5-1.5B-Instruct",
            model_revision=SHA_A,
            sampling_profile="code",
            generation_config="auto",
        )
        for k, v in over.items():
            setattr(ns, k, v)
        return ns

    def use(self, entries=None):
        """Point the launcher at a fixture registry through the one seam."""
        path = self.write({"registry_version": "0", "entries": entries or [_entry()]})
        patcher = mock.patch.dict(os.environ, {REGISTRY_ENV: path})
        patcher.start()
        self.addCleanup(patcher.stop)
        return path

    def test_no_profile_leaves_the_checkpoint_values_alone(self):
        from tnd.serve import _apply_sampling_profile

        # The registry is not even opened: this path must work on a box with no
        # PyYAML installed, so it points at a file that does not exist.
        with mock.patch.dict(os.environ, {REGISTRY_ENV: "/nonexistent/reg.yaml"}):
            self.assertEqual(
                _apply_sampling_profile(
                    self.args(sampling_profile=None), {"temperature": 0.7}),
                {"temperature": 0.7},
            )

    def test_a_resolved_profile_beats_the_checkpoint(self):
        from tnd.serve import _apply_sampling_profile

        self.use()
        self.assertEqual(
            _apply_sampling_profile(self.args(), {"temperature": 0.7, "top_p": 0.9}),
            {"temperature": 0.2, "top_p": 0.9},
        )

    def test_an_unresolvable_profile_exits_rather_than_substituting(self):
        from tnd.serve import _apply_sampling_profile

        self.use()
        with self.assertRaises(SystemExit) as ctx:
            _apply_sampling_profile(
                self.args(model="meta-llama/Llama-3-8B"), {"temperature": 0.7})
        message = str(ctx.exception)
        self.assertIn("code", message)
        self.assertIn("meta-llama/Llama-3-8B", message)

    def test_a_profile_without_a_revision_exits(self):
        from tnd.serve import _apply_sampling_profile

        self.use()
        with self.assertRaises(SystemExit) as ctx:
            _apply_sampling_profile(
                self.args(model_revision=None), {"temperature": 0.7})
        self.assertIn("--model-revision", str(ctx.exception))

    def test_an_unreadable_registry_exits_when_a_profile_was_asked_for(self):
        from tnd.serve import _apply_sampling_profile

        with mock.patch.dict(os.environ, {REGISTRY_ENV: "/nonexistent/reg.yaml"}):
            with self.assertRaises(SystemExit):
                _apply_sampling_profile(self.args(), {"temperature": 0.7})

    @unittest.skipUnless(_HAS_TRANSFORMERS, _NO_TRANSFORMERS)
    def test_the_whole_chain_from_a_real_checkpoint_to_the_server_kwargs(self):
        # Composed from the real reader, never two hand-written same-shape
        # dicts: the namespace bug this guards against is exactly what a
        # hand-built dict would hide.
        import json

        from tnd.serve import (
            _apply_sampling_profile, _checkpoint_sampling_values,
            _sampling_defaults_kwargs,
        )

        checkpoint = os.path.join(self.tmp, "ckpt")
        os.makedirs(checkpoint)
        with open(os.path.join(checkpoint, "generation_config.json"), "w") as f:
            json.dump({"temperature": 0.7, "top_p": 0.9, "top_k": 20}, f)

        self.use()
        values = _checkpoint_sampling_values("auto", checkpoint)
        self.assertEqual(values, {"temperature": 0.7, "top_p": 0.9, "top_k": 20})

        merged = _apply_sampling_profile(self.args(), values)
        self.assertEqual(merged, {"temperature": 0.2, "top_p": 0.9, "top_k": 20})

        # And the same thing through the one call the Server construction makes,
        # so the tiers cannot be composed correctly here and wired wrongly there.
        self.assertEqual(
            _sampling_defaults_kwargs(self.args(), checkpoint),
            {
                "default_temperature": 0.2,
                "default_top_p": 0.9,
                "default_top_k": 20,
            },
        )

    def test_every_allowlisted_scalar_has_a_server_argument(self):
        from tnd.serve import _to_server_kwargs

        kwargs = _to_server_kwargs({k: 1 for k in GENERATION_CONFIG_KEYS})
        self.assertEqual(
            sorted(kwargs), sorted(f"default_{k}" for k in GENERATION_CONFIG_KEYS),
        )

    def test_generation_config_off_still_lets_a_profile_apply(self):
        from tnd.serve import _apply_sampling_profile, _checkpoint_sampling_values

        self.use()
        self.assertEqual(_checkpoint_sampling_values("off", self.tmp), {})
        self.assertEqual(
            _apply_sampling_profile(self.args(), {}), {"temperature": 0.2},
        )


class CliEdge(unittest.TestCase):
    def test_empty_strings_become_none_once(self):
        # systemd expands an unset EnvironmentFile variable to an empty argv
        # word; `revision=""` would ask Hugging Face for a ref named "".
        import argparse

        from tnd.serve import _normalize_model_selection

        args = argparse.Namespace(model_revision="", sampling_profile="")
        _normalize_model_selection(args)
        self.assertIsNone(args.model_revision)
        self.assertIsNone(args.sampling_profile)

    def test_real_values_survive(self):
        import argparse

        from tnd.serve import _normalize_model_selection

        args = argparse.Namespace(model_revision=SHA_A, sampling_profile="code")
        _normalize_model_selection(args)
        self.assertEqual(args.model_revision, SHA_A)
        self.assertEqual(args.sampling_profile, "code")

    def test_the_flags_default_to_empty_and_accept_the_vocabulary(self):
        from tnd.serve import build_arg_parser

        parsed = build_arg_parser().parse_args(["--model", "m"])
        self.assertEqual(parsed.sampling_profile, "")
        self.assertEqual(parsed.model_revision, "")
        for name in PROFILE_NAMES:
            parsed = build_arg_parser().parse_args(
                ["--model", "m", "--sampling-profile", name])
            self.assertEqual(parsed.sampling_profile, name)

    def test_an_unknown_workload_is_refused_by_the_parser(self):
        from tnd.serve import build_arg_parser

        with self.assertRaises(SystemExit):
            build_arg_parser().parse_args(
                ["--model", "m", "--sampling-profile", "media"])


# Every Hugging Face read on the generation path, and the call each one makes.
# A revision that reaches the download but not the tokenizer would serve one
# commit's weights with another commit's vocabulary, and no test that checks
# only the download can see it.
# Each row: the file, the call, how many of them, and the EXPRESSION the
# revision keyword must be given. The expression matters as much as the
# keyword: `revision=None` hardcoded at a site still has the keyword, still
# reaches Hugging Face, and silently serves the repo default -- the exact
# wrong-checkpoint failure this table exists to prevent. Pinning the
# expression rejects any constant.
GENERATION_PATH_READS = (
    ("python/tnd/serve.py", "AutoConfig.from_pretrained", 2, "args.model_revision"),
    ("python/tnd/serve.py", "snapshot_download", 1, "args.model_revision"),
    ("python/tnd/serve.py", "hf_hub_download", 1, "revision"),
    ("python/tnd/tokenizer.py", "AutoTokenizer.from_pretrained", 1, "revision"),
    ("python/tnd/model_loader.py", "PretrainedConfig.get_config_dict", 1, "revision"),
    ("python/tnd/model_loader.py", "AutoConfig.from_pretrained", 1, "revision"),
    ("python/tnd/model_loader.py", "snapshot_download", 1, "revision"),
    ("python/tnd/model_loader.py", "AutoModelForCausalLM.from_pretrained", 1, "revision"),
)

# Deliberately not threaded: LLM.generate() is a separate design, and encoders
# take no sampling profile.
READS_LEFT_ALONE = (
    ("python/tnd/llm.py", "AutoConfig.from_pretrained"),
    ("python/tnd/embedder.py", "AutoConfig.from_pretrained"),
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The three source-reading cases below need the repo; run from a copied-out tree
# (the A100 gate does exactly that) they would report a misleading missing file.
HAVE_SOURCE_TREE = os.path.isdir(os.path.join(REPO_ROOT, "python", "tnd"))


def _calls_named(path, dotted):
    """Every call to `dotted` in `path`, as (line, keyword names)."""
    import ast

    def dotted_name(node):
        if isinstance(node, ast.Attribute):
            base = dotted_name(node.value)
            return f"{base}.{node.attr}" if base else node.attr
        if isinstance(node, ast.Name):
            return node.id
        return ""

    with open(os.path.join(REPO_ROOT, path), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    return [
        (node.lineno, {k.arg: k.value for k in node.keywords})
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and dotted_name(node.func) == dotted
    ]


class RevisionReachesEveryRead(unittest.TestCase):
    """Nine reads, one revision.

    An inventory, not the proof: it goes red for any site left unthreaded or
    handed a constant, and it is what keeps the count honest when a read moves.
    The value-level proof — one launch, every read observed carrying it — is
    `TheLaunchCarriesOneRevisionToEveryRead` and the loader chain below it.
    """

    @unittest.skipUnless(HAVE_SOURCE_TREE, "reads the repo, not an installed copy")
    def test_every_generation_path_read_passes_a_revision(self):
        total = 0
        for path, dotted, expected, _expr in GENERATION_PATH_READS:
            calls = _calls_named(path, dotted)
            self.assertEqual(
                len(calls), expected, f"{path}: {dotted} call count moved",
            )
            for lineno, keywords in calls:
                self.assertIn(
                    "revision", keywords, f"{path}:{lineno} {dotted} has no revision",
                )
            total += len(calls)
        self.assertEqual(total, 9)

    @unittest.skipUnless(HAVE_SOURCE_TREE, "reads the repo, not an installed copy")
    def test_no_read_is_given_a_constant_revision(self):
        # The keyword being present proves nothing on its own: `revision=None`
        # wired in at one site keeps the shape and quietly serves the repo
        # default. Every site must be handed the threaded variable by name.
        for path, dotted, _expected, expr in GENERATION_PATH_READS:
            for lineno, keywords in _calls_named(path, dotted):
                value = keywords["revision"]
                self.assertNotIsInstance(
                    value, ast.Constant,
                    f"{path}:{lineno} {dotted} is given the constant "
                    f"{ast.unparse(value)}, not the launch's revision",
                )
                self.assertEqual(
                    ast.unparse(value), expr,
                    f"{path}:{lineno} {dotted} passes {ast.unparse(value)}, "
                    f"expected {expr}",
                )

    @unittest.skipUnless(HAVE_SOURCE_TREE, "reads the repo, not an installed copy")
    def test_the_out_of_scope_reads_are_left_alone(self):
        for path, dotted in READS_LEFT_ALONE:
            for lineno, keywords in _calls_named(path, dotted):
                self.assertNotIn(
                    "revision", keywords,
                    f"{path}:{lineno} is outside this Epic\'s scope",
                )

    def test_the_tokenizer_forwards_what_it_was_given(self):
        # The one site reachable without torch. Records what Hugging Face saw.
        seen = {}

        class _Recorder:
            @staticmethod
            def from_pretrained(model, **kwargs):
                seen.update(kwargs)
                raise RuntimeError("stop before the tokenizer loads")

        from tnd.tokenizer import Tokenizer

        with mock.patch.dict(
            sys.modules, {"transformers": mock.Mock(AutoTokenizer=_Recorder)}
        ):
            with self.assertRaises(RuntimeError):
                Tokenizer("Qwen/Qwen2.5-1.5B-Instruct", revision=SHA_A)
        self.assertEqual(seen.get("revision"), SHA_A)

    def test_the_moe_config_read_forwards_what_it_was_given(self):
        # The second site reachable without torch: _read_n_routed_experts is
        # documented as never importing it. Records what the hub actually saw,
        # so this one is a value check rather than a shape check.
        seen = {}

        def _download(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop before the download")

        hub = mock.Mock(hf_hub_download=_download)
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            from tnd.serve import _read_n_routed_experts
            _read_n_routed_experts("Qwen/Qwen2.5-1.5B-Instruct", revision=SHA_A)
        self.assertEqual(seen.get("revision"), SHA_A)

    def test_the_moe_config_read_sends_none_when_no_revision_was_chosen(self):
        seen = {}

        def _download(**kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop before the download")

        hub = mock.Mock(hf_hub_download=_download)
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}):
            from tnd.serve import _read_n_routed_experts
            _read_n_routed_experts("Qwen/Qwen2.5-1.5B-Instruct", revision=None)
        self.assertIn("revision", seen)
        self.assertIsNone(seen["revision"])

    def test_no_revision_reaches_hugging_face_as_none_not_empty_string(self):
        seen = {}

        class _Recorder:
            @staticmethod
            def from_pretrained(model, **kwargs):
                seen.update(kwargs)
                raise RuntimeError("stop before the tokenizer loads")

        from tnd.tokenizer import Tokenizer

        with mock.patch.dict(
            sys.modules, {"transformers": mock.Mock(AutoTokenizer=_Recorder)}
        ):
            with self.assertRaises(RuntimeError):
                Tokenizer("Qwen/Qwen2.5-1.5B-Instruct", revision=None)
        self.assertIn("revision", seen)
        self.assertIsNone(seen["revision"])


def _bare_module(name):
    """A module that answers any attribute with a mock. Import-satisfaction only."""
    import types
    m = types.ModuleType(name)
    m.__getattr__ = lambda attr: mock.MagicMock()
    return m


def _stub_modules():
    """Let the runner and the loader import on a host with no torch.

    The stubs exist only so the imports resolve. Every assertion below reads a
    value THIS repo's code passed, recorded at a seam the test patched, so a
    permissive stub cannot make one pass for the wrong reason -- it can only
    stop the module loading at all.
    """
    import types

    def module(name):
        m = types.ModuleType(name)
        m.__getattr__ = lambda attr: mock.MagicMock()
        return m

    torch = module("torch")
    torch.dtype = type("dtype", (), {})
    for name in ("float16", "bfloat16", "float32"):
        setattr(torch, name, torch.dtype())
    nn = module("torch.nn")
    nn.Module = type("Module", (), {})
    torch.nn = nn
    safetensors_torch = module("safetensors.torch")
    safetensors_torch.load_file = mock.MagicMock()
    return {
        "torch": torch,
        "torch.nn": nn,
        "torch.nn.functional": module("torch.nn.functional"),
        "torch.distributed": module("torch.distributed"),
        "torch.utils": module("torch.utils"),
        "safetensors": module("safetensors"),
        "safetensors.torch": safetensors_torch,
        "transformers": mock.Mock(
            PretrainedConfig=mock.Mock(
                get_config_dict=lambda m, **k: ({"model_type": "qwen2"}, {}),
            ),
            AutoConfig=mock.Mock(from_pretrained=lambda m, **k: _StubConfig()),
        ),
    }


class _StubConfig:
    """Enough of a Hugging Face config to reach the weights and size the KV pool.

    The geometry fields are what auto-config multiplies out; without them it
    cannot run, and the first of the two `serve.py` config reads never happens.
    """

    architectures = ["Qwen2ForCausalLM"]
    model_type = "qwen2"
    num_hidden_layers = 2
    num_attention_heads = 4
    num_key_value_heads = 2
    hidden_size = 128
    head_dim = 32
    intermediate_size = 256
    max_position_embeddings = 2048
    vocab_size = 1000
    torch_dtype = "float16"
    tie_word_embeddings = False
    rope_scaling = None
    index_topk = None
    indexer_types = None


class RevisionSurvivesTheForwardingChain(unittest.TestCase):
    """One commit, followed through every handoff between the reads.

    Pinning the expression at each terminal read cannot see the handoffs
    BETWEEN them: every terminal call legitimately reads `revision=revision`
    from its own parameter, so an intermediate handoff set to `None` leaves all
    nine terminal expressions untouched and still loads the wrong checkpoint.
    Two of those handoffs -- `_resolve_model_path` and `_load_via_hf` -- pass
    the revision POSITIONALLY, which no keyword inventory can see at all.

    So these cases run the code and record what arrives.
    """

    def _runner_hands_load_model(self, revision):
        seen = {}

        def recorder(model_name_or_path, **kwargs):
            seen.update(kwargs)
            raise RuntimeError("stop before any weight is loaded")

        with mock.patch.dict(sys.modules, _stub_modules()):
            from tnd.model_runner import GenerationModelRunner
            import tnd.model_runner_base as base
            with mock.patch.object(base, "load_model", recorder):
                with self.assertRaises(RuntimeError):
                    GenerationModelRunner(
                        model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
                        dtype="float16", device="cuda",
                        num_gpu_blocks=16, block_size=16,
                        trust_remote_code=False, revision=revision,
                        enable_cuda_graph=False, max_batch_size=1,
                        max_blocks_per_seq=8, max_num_batched_tokens=64,
                    )
        return seen

    def test_the_runner_hands_load_model_the_revision_it_was_given(self):
        self.assertEqual(self._runner_hands_load_model(SHA_A).get("revision"), SHA_A)

    def test_the_runner_hands_load_model_none_when_nothing_was_pinned(self):
        seen = self._runner_hands_load_model(None)
        self.assertIn("revision", seen)
        self.assertIsNone(seen["revision"])

    def _loader_junctions(self, revision):
        """Drive the loader and record the revision at each handoff below it."""
        seen = {}
        # Owned and cleaned: a bare mkdtemp here leaks a directory per run.
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)

        with mock.patch.dict(sys.modules, _stub_modules()):
            import tnd.model_loader as loader

            def config_read(model, **kwargs):
                seen["get_config_dict"] = kwargs.get("revision", "<absent>")
                return ({"model_type": "qwen2"}, {})

            def to_weights(*args, **kwargs):
                seen["_load_weights"] = kwargs.get("revision", "<absent>")
                raise RuntimeError("stop before the weights")

            stub_transformers = mock.Mock(
                PretrainedConfig=mock.Mock(get_config_dict=config_read),
                AutoConfig=mock.Mock(from_pretrained=lambda m, **k: _StubConfig()),
            )
            with mock.patch.dict(sys.modules, {"transformers": stub_transformers}), \
                 mock.patch.object(loader, "get_model_class",
                                   lambda arch: (lambda cfg: mock.MagicMock())), \
                 mock.patch.object(loader, "_load_weights", to_weights):
                with self.assertRaises(RuntimeError):
                    loader.load_model(
                        "Qwen/Qwen2.5-1.5B-Instruct", dtype="float16",
                        device="cuda", revision=revision,
                    )

            # Both of these take the revision POSITIONALLY.
            def resolve_path(model_name_or_path, rev=None, *a, **k):
                seen["_resolve_model_path"] = rev
                return work.name               # empty -> falls through to the HF path

            def via_hf(*args, **kwargs):
                seen["_load_via_hf"] = (
                    args[6] if len(args) > 6 else kwargs.get("revision", "<absent>")
                )
                raise RuntimeError("stop before the download")

            with mock.patch.object(loader, "_resolve_model_path", resolve_path), \
                 mock.patch.object(loader, "_load_via_hf", via_hf):
                with self.assertRaises(RuntimeError):
                    loader._load_weights(
                        mock.MagicMock(), "Qwen/Qwen2.5-1.5B-Instruct",
                        sys.modules["torch"].float16, "cuda", False,
                        _StubConfig(), revision=revision,
                    )
        return seen

    def test_every_loader_handoff_carries_the_selected_commit(self):
        seen = self._loader_junctions(SHA_B)
        self.assertEqual(seen, {
            "get_config_dict": SHA_B,
            "_load_weights": SHA_B,
            "_resolve_model_path": SHA_B,
            "_load_via_hf": SHA_B,
        })

    def test_every_loader_handoff_carries_none_when_nothing_was_pinned(self):
        # Not the empty string: the hub reads "" as a ref literally named "",
        # and raises on the refs/ path rather than falling back to the default.
        seen = self._loader_junctions(None)
        self.assertEqual(set(seen), {
            "get_config_dict", "_load_weights",
            "_resolve_model_path", "_load_via_hf",
        })
        for site, value in seen.items():
            self.assertIsNone(value, f"{site} received {value!r}, not None")


class _LaunchReachedTheDeepestRead(Exception):
    """Raised by the last recorder so the launch ends where the test chose."""


# What one launch must perform, by site and call count. Sums to nine: the two
# `serve.py` AutoConfig sites plus the loader's, the launcher's download plus
# the loader's, the tokenizer, the transformers-floor read, the MoE
# routed-expert lookup, and the weight fallback.
EXPECTED_READS = {
    "AutoConfig": 3,
    "snapshot_download": 2,
    "AutoTokenizer": 1,
    "get_config_dict": 1,
    "hf_hub_download": 1,
    "AutoModelForCausalLM": 1,
}


class TheLaunchCarriesOneRevisionToEveryRead(unittest.TestCase):
    """One launch, one commit, all nine Hugging Face reads observed carrying it.

    `serve.main()` runs for real with the production tokenizer, runner, loader
    and weight fallback. Only the Hugging Face entry points are replaced, and
    each records what it was handed.

    **Three of TND's own functions are patched, and each is load-bearing** --
    saying so because a launch that quietly fakes half the system proves less
    than it appears to:

    * `_device_profile` returns a fixed device rather than reading a GPU. This
      is what lets auto-config run, and auto-config is what performs the first
      of the two `serve.py` config reads. Without it the launch skips that read
      entirely.
    * the two preload guards are made no-ops. Both re-exec the interpreter, so
      no in-process launch can survive them.

    The invocation is also deliberately *unusual*: `--tensor-parallel-size 2`
    with a routed-expert count divisible by two, because the MoE lookup fires
    nowhere else. No single realistic launch performs all nine reads; this one
    is configured so that it does.

    The launch ends where this test chooses -- the deepest recorder raises, and
    only that exception is caught -- so a launch that dies early fails rather
    than reporting a shorter map.
    """

    DEVICE = {"name": "test-device", "cc": "8.0", "vram_gb": 40.0,
              "bandwidth_gbs": 1555.0, "sms": 108}

    def _launch(self, revision_argv, profile=None):
        """Run `serve.main()` and return {read -> [revision each call got]}."""
        seen = {}
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        with open(os.path.join(work.name, "config.json"), "w", encoding="utf-8") as f:
            # n_routed_experts divides the TP world, which is what arms the
            # routed-expert read.
            json.dump({"model_type": "qwen2",
                       "architectures": ["Qwen2ForCausalLM"],
                       "n_routed_experts": 4}, f)

        def record(site, result=None, terminal=False):
            def call(*args, **kwargs):
                seen.setdefault(site, []).append(
                    kwargs.get("revision", "<no revision argument>"))
                if terminal:
                    raise _LaunchReachedTheDeepestRead(site)
                return result() if callable(result) else (
                    _StubConfig() if result is None else result)
            return call

        stubs = _stub_modules()
        stubs.update({
            "_tnd_server": _bare_module("_tnd_server"),
            "tnd._tnd_server": _bare_module("tnd._tnd_server"),
            "transformers": mock.Mock(
                AutoConfig=mock.Mock(from_pretrained=record("AutoConfig")),
                AutoTokenizer=mock.Mock(from_pretrained=record(
                    "AutoTokenizer", lambda: mock.MagicMock(__len__=lambda s: 1000))),
                PretrainedConfig=mock.Mock(get_config_dict=record(
                    "get_config_dict", ({"model_type": "qwen2"}, {}))),
                AutoModelForCausalLM=mock.Mock(from_pretrained=record(
                    "AutoModelForCausalLM", terminal=True)),
            ),
            "huggingface_hub": mock.Mock(
                snapshot_download=record("snapshot_download", work.name),
                hf_hub_download=record(
                    "hf_hub_download", os.path.join(work.name, "config.json")),
            ),
        })

        argv = ["tnd-serve", "--model", "Qwen/Qwen2.5-1.5B-Instruct",
                "--model-revision", revision_argv,
                "--tensor-parallel-size", "2",
                "--num-gpu-blocks", "16", "--max-num-seqs", "1",
                "--max-num-batched-tokens", "64"]
        # No --max-blocks-per-seq: leaving it unset is what reaches the second
        # serve.py config read. No --no-auto-config: auto-config reaches the first.
        env = {"TND_MOE_EP_HYBRID": "0"}
        if profile is not None:
            registry = os.path.join(work.name, "registry.yaml")
            with open(registry, "w", encoding="utf-8") as f:
                yaml.safe_dump({"registry_version": "0", "entries": [{
                    "family": "Qwen", "model": "Qwen2.5 1.5B Instruct",
                    "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                    "revision": revision_argv,
                    "architecture": "Qwen2ForCausalLM", "limitations": [],
                    "profiles": {"code": _profile()},
                }]}, f)
            argv += ["--sampling-profile", profile]
            env[REGISTRY_ENV] = registry

        with mock.patch.dict(sys.modules, stubs), \
             mock.patch.dict(os.environ, env):
            import tnd.serve as serve
            import tnd.model_loader as loader
            import tnd.sampling_profiles as profiles

            real_resolve = profiles.resolve

            def resolve_recording(reg, model_id, revision, name):
                seen.setdefault("profile_resolve", []).append(revision)
                return real_resolve(reg, model_id, revision, name)

            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(serve, "_device_profile", lambda: self.DEVICE), \
                 mock.patch.object(serve, "_ep_nccl_preload_guard", lambda: None), \
                 mock.patch.object(serve, "_libstdcxx_preload_guard", lambda: None), \
                 mock.patch.object(loader, "get_model_class",
                                   lambda arch: (lambda cfg: mock.MagicMock())), \
                 mock.patch.object(profiles, "resolve", resolve_recording):
                # Only the recorder's own exception is tolerated: anything else
                # means the launch died before reaching the deepest read.
                with self.assertRaises(_LaunchReachedTheDeepestRead):
                    serve.main()
        return seen

    def _assert_shape(self, seen, extra=()):
        self.assertEqual(sorted(seen), sorted(list(EXPECTED_READS) + list(extra)))
        for site, count in EXPECTED_READS.items():
            self.assertEqual(
                len(seen[site]), count,
                f"{site} was called {len(seen[site])} times, expected {count}",
            )
        self.assertEqual(
            sum(len(seen[s]) for s in EXPECTED_READS), 9,
            "the launch no longer performs nine Hugging Face reads",
        )

    def test_one_launch_hands_the_selected_commit_to_all_nine_reads(self):
        seen = self._launch(SHA_A, profile="code")
        self._assert_shape(seen, extra=("profile_resolve",))
        for site, values in seen.items():
            for value in values:
                self.assertEqual(
                    value, SHA_A,
                    f"{site} was handed {value!r}, not the launch's revision",
                )

    def test_an_unset_flag_reaches_all_nine_reads_as_none_never_empty_string(self):
        # No profile: one cannot resolve without a revision, and that refusal
        # has its own case. systemd expands an unset EnvironmentFile variable to
        # "", and the hub reads "" as a ref literally named empty string -- a
        # 404 rather than the repository default.
        seen = self._launch("")
        self._assert_shape(seen)
        for site, values in seen.items():
            for value in values:
                self.assertIsNone(value, f"{site} was handed {value!r}, not None")


if __name__ == "__main__":
    unittest.main()
