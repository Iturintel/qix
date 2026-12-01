"""`model_loader._resolve_model_path` loads offline from a partial HF cache.

A cache fetched with `allow_patterns` holds config, tokenizer and shards but
not README.md, LICENSE or .gitattributes. huggingface_hub >= 1.x then raises
IncompleteSnapshotError (a LocalEntryNotFoundError) from `snapshot_download`
under HF_HUB_OFFLINE=1. These tests build a fake cache and mock that error.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "python"))

pytest.importorskip("huggingface_hub")
from huggingface_hub import constants
from huggingface_hub.errors import LocalEntryNotFoundError

import tnd.model_loader as ml

REPO = "org/name"
COMMIT = "a" * 40
SHARDS = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]


class IncompleteSnapshotError(LocalEntryNotFoundError):
    """Stand-in for huggingface_hub>=1.x errors.IncompleteSnapshotError."""


def _cache(tmp_path, monkeypatch, shards=SHARDS, extras=()):
    hub = tmp_path / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    storage = hub / "models--org--name"
    (storage / "refs").mkdir(parents=True)
    (storage / "refs" / "main").write_text(COMMIT)
    snap = storage / "snapshots" / COMMIT
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "tokenizer.json").write_text("{}")
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {f"w{i}": s for i, s in enumerate(SHARDS)}}))
    for s in shards:
        (snap / s).write_bytes(b"x")
    for e in extras:
        (snap / e).write_text("x")
    return str(snap)


def _offline(monkeypatch, calls):
    def fake(repo_id, revision=None, allow_patterns=None, **kw):
        calls.append(allow_patterns)
        raise IncompleteSnapshotError(
            f"The cached snapshot for '{repo_id}' is incomplete: 3 file(s) are "
            "missing (.gitattributes, LICENSE, README.md).")
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake)


def test_complete_cache_returns_the_snapshot_and_asks_only_for_loader_files(
        tmp_path, monkeypatch):
    snap = _cache(tmp_path, monkeypatch,
                  extras=(".gitattributes", "LICENSE", "README.md"))
    calls = []

    def fake(repo_id, revision=None, allow_patterns=None, **kw):
        calls.append((revision, list(allow_patterns)))
        return snap
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake)
    assert ml._resolve_model_path(REPO) == snap
    assert calls[0][0] is None and "config.json" in calls[0][1]
    assert not any(p in ("*", "README.md", "LICENSE", "*.py") for p in calls[0][1])
    assert calls[1] == (COMMIT, SHARDS)


def test_partial_cache_offline_loads_from_the_cached_folder(tmp_path, monkeypatch):
    snap = _cache(tmp_path, monkeypatch)
    calls = []
    _offline(monkeypatch, calls)
    assert ml._resolve_model_path(REPO) == snap
    assert len(calls) == 1


def test_cache_missing_a_shard_fails_naming_the_shard(tmp_path, monkeypatch):
    _cache(tmp_path, monkeypatch, shards=SHARDS[:1])
    _offline(monkeypatch, [])
    with pytest.raises(FileNotFoundError, match=SHARDS[1]):
        ml._resolve_model_path(REPO)


def test_no_cache_reraises_the_hub_error(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "empty"))
    _offline(monkeypatch, [])
    with pytest.raises(LocalEntryNotFoundError):
        ml._resolve_model_path(REPO)


def test_local_directory_is_returned_unchanged(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a local directory must not reach the hub")
    monkeypatch.setattr("huggingface_hub.snapshot_download", boom)
    assert ml._resolve_model_path(str(tmp_path)) == str(tmp_path)


def test_trust_remote_code_adds_python_files(tmp_path, monkeypatch):
    snap = _cache(tmp_path, monkeypatch)
    calls = []

    def fake(repo_id, revision=None, allow_patterns=None, **kw):
        calls.append(list(allow_patterns))
        return snap
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake)
    ml._resolve_model_path(REPO, trust_remote_code=True)
    assert "*.py" in calls[0]


def test_patterns_carry_the_chat_template_file(tmp_path, monkeypatch):
    # The C++ tokenizer reads <folder>/chat_template.jinja (tokenizer.cpp);
    # gpt-oss keeps its template only there.
    assert any(p in ("*.jinja", "chat_template*") for p in ml._LOADER_META_PATTERNS)


def test_single_file_cache_without_weights_is_refused(tmp_path, monkeypatch):
    snap = _cache(tmp_path, monkeypatch, shards=())
    os.remove(os.path.join(snap, "model.safetensors.index.json"))
    _offline(monkeypatch, [])
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        ml._resolve_model_path(REPO)
    open(os.path.join(snap, "model.safetensors"), "wb").close()
    assert ml._resolve_model_path(REPO) == snap


def test_no_ref_does_not_guess_a_lone_snapshot(tmp_path, monkeypatch):
    # Same rule as csrc/serve_auto/model_config.cpp:cached_config_path.
    snap = _cache(tmp_path, monkeypatch)
    os.remove(os.path.join(os.path.dirname(os.path.dirname(snap)), "refs", "main"))
    _offline(monkeypatch, [])
    with pytest.raises(LocalEntryNotFoundError):
        ml._resolve_model_path(REPO)
    assert ml._resolve_model_path(REPO, revision=COMMIT) == snap


def test_v4_snapshot_dir_takes_the_complete_cached_folder(tmp_path, monkeypatch):
    from tnd.models.deepseek_v4_weights import resolve_snapshot_dir
    snap = _cache(tmp_path, monkeypatch)
    _offline(monkeypatch, [])
    assert resolve_snapshot_dir(REPO) == snap
    os.remove(os.path.join(snap, SHARDS[1]))
    with pytest.raises(FileNotFoundError):
        resolve_snapshot_dir(REPO)
