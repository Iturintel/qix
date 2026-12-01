"""Resolve the sampling values approved for one checkpoint and one workload.

The registry answers a single question: *given this exact model at this exact
commit, and this workload, which sampling scalars did somebody approve?* It
never guesses. A combination it does not carry raises, so the launcher can stop
rather than serve values the operator did not ask for.

Where it sits: the resolved values are tier 2 of four. A request beats them, they
beat the checkpoint's ``generation_config.json`` (tier 3), and that beats the
protocol defaults. Tiers 2 and 3 both settle at startup, so :func:`merge`
collapses them into the one dict the launcher hands to the C++ server, and the
tier-1 comparison happens later, inside the request parser.

Two things are deliberate. The key includes the **revision**: an approval was
measured against a commit, and applying it to whatever ``main`` holds today would
be a different claim. And ``yaml`` is imported **inside** :func:`load_registry`,
which runs only when a profile is actually requested, so importing *this module*
never requires PyYAML.

That is a property of this module only, not of the server. ``tnd.serve`` imports
``transformers``, which reaches ``huggingface_hub.utils._fixes`` and imports
``yaml`` unconditionally, so a serving box needs PyYAML whether or not it ever
asks for a profile. The laziness here buys a clean error boundary — a missing
PyYAML surfaces as a :class:`RegistryError` naming the install command rather
than a traceback — and nothing more.
"""

from __future__ import annotations

import os
import re
from typing import Any

from tnd.generation_config import GENERATION_CONFIG_KEYS, value_in_range

# The workloads the operator is asked to choose between. `general` is the
# catch-all; `streaming` is a label for a decoding style, not HTTP streaming.
PROFILE_NAMES = ("general", "streaming", "code")

# The one fixture seam, shared with the launcher and the configurator. Unset in
# production; an explicit `path` argument still beats it, so a caller that must
# read the shipped file — the postinst hint — cannot be redirected by it.
REGISTRY_ENV = "TND_SAMPLING_PROFILES"

BUNDLED_REGISTRY = os.path.join(os.path.dirname(__file__), "sampling_profiles.yaml")

# A version this build understands. An unrecognised one is refused rather than
# ignored: a newer file may mean fields whose absence changes what is served.
KNOWN_REGISTRY_VERSIONS = ("0",)

# Where a value came from, and how far it got. Both are closed sets so that
# provenance stays answerable years later; free text would not be.
SOURCES = (
    "checkpoint_generation_config",
    "vendor_guidance",
    "seeded_evaluation",
    "owner_prepared_config",
)
APPROVALS = ("candidate", "approved_to_ship")
APPROVAL_BASES = ("evaluation_evidence", "owner_approval")

# Encoders live in the same model registry but take no sampling profile: they
# emit an embedding, and there is no token to sample.
ENCODER_ARCHITECTURES = (
    "BertModel",
    "BertForMaskedLM",
    "RobertaModel",
    "XLMRobertaModel",
)

REQUIRED_ENTRY_FIELDS = ("family", "model", "model_id", "revision", "architecture")

# Every key the schema describes, per level. Anything else is refused, because a
# key nobody reads is indistinguishable from one that works: an author who wrote
# it gets no signal that it does nothing. The required-field checks already catch
# a misspelt *required* key — a bare `revison` fails because `revision` is then
# missing — but they cannot catch a key added beside the valid ones, such as
# `approval_bassis` on a `candidate` profile, where the correctly spelled key is
# legitimately absent. A future schema arrives with a new registry_version, which
# this build refuses outright, so strictness costs no forward compatibility.
REGISTRY_KEYS = frozenset({"registry_version", "entries"})
ENTRY_KEYS = frozenset(REQUIRED_ENTRY_FIELDS) | {"limitations", "profiles"}
PROFILE_KEYS = frozenset({
    "values", "source", "source_ref", "approval", "approval_basis",
})

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


class RegistryError(Exception):
    """The registry file is missing, unparseable, or violates the schema."""


class UnknownProfile(Exception):
    """The requested (model_id, revision, profile) is not served by the registry."""


def _supported_architectures() -> list[str]:
    """Every architecture the engine can load, read from the model registry.

    Imported here rather than at module scope so the configurator does not pull
    the engine package in just to print a menu. There is no second list.
    """
    from tnd.models import SUPPORTED_ARCHITECTURES

    return list(SUPPORTED_ARCHITECTURES)


def _causal_architectures() -> list[str]:
    """Those an operator may pick a profile for — the encoders removed."""
    return [a for a in _supported_architectures() if a not in ENCODER_ARCHITECTURES]


def _reject_unknown_keys(mapping: dict, allowed: frozenset, where: str) -> None:
    """Refuse anything the schema does not describe, naming it.

    Silently ignoring a key an author wrote is the failure mode this whole file
    exists to avoid: they would believe a value is being served when it is not.
    """
    # Ordered by `repr`, not by the keys themselves: YAML mapping keys need not
    # be strings, and sorting a mix of `7` and `"entrys"` raises TypeError —
    # which would escape as a raw error from a function whose whole contract is
    # that a malformed file yields RegistryError.
    unknown = sorted(set(mapping) - allowed, key=repr)
    if unknown:
        raise RegistryError(
            f"{where}: unknown key(s) {', '.join(repr(k) for k in unknown)}; "
            f"allowed: {', '.join(sorted(allowed))}"
        )


def _require_str(value: Any, field: str, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise RegistryError(f"{where}: {field} must be a non-empty string, got {value!r}")
    return value


def _validate_profile(prof: Any, name: str, where: str) -> None:
    where = f"{where} profile {name!r}"
    if name not in PROFILE_NAMES:
        raise RegistryError(f"{where}: unknown workload; known: {', '.join(PROFILE_NAMES)}")
    if not isinstance(prof, dict):
        raise RegistryError(f"{where}: must be a mapping, got {type(prof).__name__}")
    _reject_unknown_keys(prof, PROFILE_KEYS, where)

    values = prof.get("values")
    if not isinstance(values, dict) or not values:
        raise RegistryError(f"{where}: values must be a non-empty mapping")
    for key, value in values.items():
        if key not in GENERATION_CONFIG_KEYS:
            raise RegistryError(
                f"{where}: {key!r} is not a profile scalar; "
                f"allowed: {', '.join(GENERATION_CONFIG_KEYS)}"
            )
        # The same range table the checkpoint loader enforces. There a bad value
        # is dropped so the server still starts; here an author typed it into a
        # file under review, so it is an error.
        if not value_in_range(key, value):
            raise RegistryError(f"{where}: {key}={value!r} is outside the allowed range")

    source = _require_str(prof.get("source"), "source", where)
    if source not in SOURCES:
        raise RegistryError(f"{where}: source {source!r} is not one of {', '.join(SOURCES)}")
    _require_str(prof.get("source_ref"), "source_ref", where)

    approval = _require_str(prof.get("approval"), "approval", where)
    if approval not in APPROVALS:
        raise RegistryError(
            f"{where}: approval {approval!r} is not one of {', '.join(APPROVALS)}"
        )

    basis = prof.get("approval_basis")
    if approval == "approved_to_ship":
        basis = _require_str(basis, "approval_basis", where)
        if basis not in APPROVAL_BASES:
            raise RegistryError(
                f"{where}: approval_basis {basis!r} is not one of "
                f"{', '.join(APPROVAL_BASES)}"
            )
    elif basis is not None:
        # Nothing has been approved, so there is no basis to record.
        raise RegistryError(
            f"{where}: approval_basis is set on a {approval!r} profile"
        )


def _validate_entry(entry: Any, index: int, path: str, seen: set) -> None:
    where = f"{path}: entry {index}"
    if not isinstance(entry, dict):
        raise RegistryError(f"{where}: must be a mapping, got {type(entry).__name__}")
    if isinstance(entry.get("model_id"), str) and entry["model_id"]:
        where = f"{where} ({entry['model_id']})"
    _reject_unknown_keys(entry, ENTRY_KEYS, where)

    for field in REQUIRED_ENTRY_FIELDS:
        _require_str(entry.get(field), field, where)

    revision = entry["revision"]
    if not _REVISION_RE.match(revision):
        raise RegistryError(
            f"{where}: revision {revision!r} is not a 40-character lowercase "
            "commit sha — a branch name is not a pin"
        )

    architecture = entry["architecture"]
    if architecture not in _supported_architectures():
        raise RegistryError(
            f"{where}: architecture {architecture!r} is not one the engine serves"
        )

    key = (entry["model_id"], revision)
    if key in seen:
        raise RegistryError(f"{where}: duplicate (model_id, revision)")
    seen.add(key)

    # Required so an author has to state that they considered the gaps; empty is
    # how they say "none known".
    limitations = entry.get("limitations")
    if not isinstance(limitations, list):
        raise RegistryError(f"{where}: limitations is required and must be a list")
    for item in limitations:
        _require_str(item, "each limitation", where)

    profiles = entry.get("profiles")
    if not isinstance(profiles, dict):
        raise RegistryError(f"{where}: profiles is required and must be a mapping")
    for name, prof in profiles.items():
        _validate_profile(prof, name, where)


def _validate_registry(data: Any, path: str) -> None:
    if not isinstance(data, dict):
        raise RegistryError(
            f"{path}: the top-level document must be a mapping, "
            f"got {type(data).__name__}"
        )

    _reject_unknown_keys(data, REGISTRY_KEYS, path)

    version = data.get("registry_version")
    if not isinstance(version, str) or version not in KNOWN_REGISTRY_VERSIONS:
        raise RegistryError(
            f"{path}: registry_version {version!r} is not one this build knows "
            f"({', '.join(KNOWN_REGISTRY_VERSIONS)})"
        )

    entries = data.get("entries")
    if not isinstance(entries, list):
        raise RegistryError(f"{path}: entries is required and must be a list")

    seen: set = set()
    for index, entry in enumerate(entries):
        _validate_entry(entry, index, path, seen)


def registry_path(path: str | None = None) -> str:
    """Which file a registry read will open.

    Precedence: an explicit ``path``, then ``TND_SAMPLING_PROFILES``, then the
    file bundled with the package. A caller that must read the shipped file
    whatever the environment says — the postinst hint — passes it explicitly.
    """
    return path or os.environ.get(REGISTRY_ENV) or BUNDLED_REGISTRY


def load_registry(path: str | None = None) -> dict:
    """Read and fully validate a registry file.

    Never returns a silently empty registry — a missing or malformed file
    raises, naming the path that was read. See :func:`registry_path` for which
    file that is.
    """
    resolved = registry_path(path)

    try:
        import yaml
    except ImportError as exc:
        raise RegistryError(
            f"{resolved}: a sampling profile was requested but PyYAML is not "
            f"installed ({exc}). Install it with `apt install python3-yaml` or "
            "`pip install pyyaml`."
        ) from exc

    if not os.path.isfile(resolved):
        raise RegistryError(f"{resolved}: no such registry file")
    try:
        with open(resolved, "r", encoding="utf-8") as f:
            # safe_load, never load: this is an operator-editable file on a
            # client box and must not be able to construct Python objects.
            data = yaml.safe_load(f)
    except Exception as exc:
        raise RegistryError(f"{resolved}: {exc}") from exc

    _validate_registry(data, resolved)
    return data


def _unservable_reason(entry: dict, profile: str) -> str | None:
    """Why this entry cannot serve this workload, or None if it can.

    The single admissibility rule, asked two ways. :func:`selectable` asks it of
    every workload to build the menus and the postinst hint; :func:`resolve`
    asks it of the one that was requested and turns the answer into the error.
    One implementation is what stops a menu offering something that then fails
    at launch.
    """
    if entry["architecture"] not in _causal_architectures():
        return (
            f"{entry['architecture']} is an encoder — it emits an embedding, so "
            "there is no token to sample and no profile to apply"
        )

    prof = entry["profiles"].get(profile)
    if prof is None:
        available = sorted(entry["profiles"])
        return (
            f"no {profile!r} profile; it carries "
            f"{', '.join(available) if available else 'no profiles'}"
        )
    if prof["approval"] != "approved_to_ship":
        return f"the {profile!r} profile is {prof['approval']!r} and is never served"
    return None


def selectable(reg: dict) -> list[dict]:
    """The entries an operator may actually be offered.

    Eligible architecture **and** at least one ``approved_to_ship`` profile. The
    returned entries carry only those approved profiles, so the postinst hint,
    both menus and :func:`resolve` all answer from the same rule — a
    candidate-only registry cannot advertise a flow that then fails.
    """
    out = []
    for entry in reg.get("entries", []):
        approved = {
            name: prof
            for name, prof in entry["profiles"].items()
            if _unservable_reason(entry, name) is None
        }
        if approved:
            out.append({**entry, "profiles": approved})
    return out


def resolve(
    reg: dict, model_id: str, revision: str | None, profile: str
) -> dict[str, float | int]:
    """The approved values for one (model_id, revision, profile), or raise.

    Partial by design. Every failure names what the registry does contain, since
    the caller's next move is to correct the launch line.
    """
    if profile not in PROFILE_NAMES:
        raise UnknownProfile(
            f"unknown workload {profile!r}; known: {', '.join(PROFILE_NAMES)}"
        )
    if not revision:
        raise UnknownProfile(
            f"{model_id}: a sampling profile is approved against one commit, so "
            "selecting one requires --model-revision"
        )

    entries = reg.get("entries", [])
    match = next(
        (e for e in entries if e["model_id"] == model_id and e["revision"] == revision),
        None,
    )
    if match is None:
        known_revisions = [e["revision"] for e in entries if e["model_id"] == model_id]
        if known_revisions:
            raise UnknownProfile(
                f"{model_id}: the registry carries no entry at revision "
                f"{revision}; it has {', '.join(known_revisions)}"
            )
        known_models = sorted({e["model_id"] for e in entries})
        raise UnknownProfile(
            f"{model_id}: not in the registry; it carries "
            f"{', '.join(known_models) if known_models else 'no entries'}"
        )

    reason = _unservable_reason(match, profile)
    if reason is not None:
        raise UnknownProfile(f"{model_id}@{revision}: {reason}")
    return dict(match["profiles"][profile]["values"])


def merge(
    profile_values: dict[str, float | int], checkpoint_values: dict[str, float | int]
) -> dict[str, float | int]:
    """Tier 2 over tier 3, in the bare-key namespace.

    Both sides speak ``temperature``, not ``default_temperature``; the launcher
    renames once, after this merge, on the way into the ``Server(...)`` call.
    Merging in the server's namespace would emit kwargs it does not accept and
    silently fail to override the fields it does.
    """
    return {**checkpoint_values, **profile_values}
