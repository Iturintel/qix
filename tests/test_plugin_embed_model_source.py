"""LLM.embed() reuses the model source's root and does not open it again (#1090 finding, #1035).

``LLM.__init__`` opens the model through a configured MODEL_SOURCE provider and keeps
the local root it returned. ``LLM.embed()`` builds a sibling ``Embedder`` from that
root. Before the fix, ``Embedder.__init__`` handed the root to the provider's ``open``
as if it were a model uri; a provider that allows only the names it serves refused it,
and ``embed()`` stopped with exit 2.

CPU only. The plugin host is replaced by a stand-in library whose MODEL_SOURCE allows
one uri, so no build tree is needed.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd import _plugins  # noqa: E402

_URI = "org/secret"


class _AllowListHost:
    """Stands in for libtnd_paged_core's plugin-host C API: one allowed uri."""

    def __init__(self, root):
        self.root = root
        self.opened = []  # every uri handed to the MODEL_SOURCE open

    def tnd_ph_load(self, role, path, why, why_len):
        return _plugins.OK

    def tnd_ph_table(self, buf, n):
        return 0

    def tnd_ph_model_open(self, model, revision, root, root_len, why, why_len):
        self.opened.append(model.decode())
        if model.decode() != _URI:
            why.value = b"model source: " + model + b" is not on the allow list"
            return _plugins.FATAL
        root.value = self.root.encode()
        return _plugins.OPENED


@pytest.fixture
def host(tmp_path, monkeypatch):
    fake = _AllowListHost(str(tmp_path / "local-root"))
    monkeypatch.setattr(_plugins, "_lib", fake)
    monkeypatch.setattr(_plugins, "_opened_roots", {}, raising=False)
    monkeypatch.setenv("TND_PLUGIN_CONFIG", str(tmp_path / "plugins.json"))
    return fake


def test_the_root_a_source_returned_is_not_opened_again(host):
    root, _ = _plugins.model_root(_URI)
    assert root == host.root
    # The second caller in this process (the Embedder behind LLM.embed) gets the same
    # root back without a second open; before the fix the root went to open and exit 2.
    assert _plugins.model_root(root) == (root, None)
    assert host.opened == [_URI]


def test_llm_embed_builds_its_embedder_on_the_opened_root(host, monkeypatch):
    pytest.importorskip("transformers")  # tnd.llm and tnd.embedder import it at module load
    from tnd import embedder as embedder_mod
    from tnd.llm import LLM

    root, _ = _plugins.model_root(_URI)  # what LLM.__init__ does first

    class _Reached(Exception):
        pass

    def _stop_after_the_source(model, **_kw):  # first call after model_root in Embedder
        raise _Reached(model)

    monkeypatch.setattr(embedder_mod.session_log, "log_llm_init", _stop_after_the_source)

    llm = object.__new__(LLM)
    llm.tokenizer = type("T", (), {"encode": staticmethod(lambda s: [1, 2, 3])})()
    llm._max_blocks_per_seq, llm._block_size = 4, 16
    llm._compat_model, llm._compat_dtype, llm._compat_device = root, "auto", "cpu"
    llm._compat_trust_remote_code, llm._compat_embedder = False, None

    with pytest.warns(DeprecationWarning), pytest.raises(_Reached) as e:
        llm.embed("hello")
    assert e.value.args[0] == root
    assert host.opened == [_URI], "embed() handed the local root to the provider's open"
