"""tnd.LLM refuses a draft model while a plugin config is set (plan item P20).

The file once held the
rank guard of PR 4 (`_refuse_plugins_until_the_rank_loads_them`); PR 5 removed that guard,
and its tests with it, when the rank learned to load plugins (tests/test_plugin_rank_order.py).
"""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))


# --- The draft model of tnd.LLM(draft_model=...) ----------------------------------------
# D46 section 3, R-23: the draft model loads by name and bypasses MODEL_SOURCE, so v1.0
# refuses it while a plugin config is set. The refusal runs before the first model read.

def _llm(monkeypatch):
    """tnd.llm; on a box with no transformers, a stand-in for its one import."""
    try:
        import transformers  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "transformers",
                            types.SimpleNamespace(AutoConfig=type("AutoConfig", (), {})))
        monkeypatch.delitem(sys.modules, "tnd.llm", raising=False)
    from tnd import llm
    return llm


def _llm_that_fails_on_any_read(monkeypatch):
    llm = _llm(monkeypatch)

    def read(*_a, **_k):
        raise AssertionError("a model read ran")

    for name in ("Tokenizer", "GenerationModelRunner", "PagedAttentionEngine"):
        monkeypatch.setattr(llm, name, read)
    monkeypatch.setattr(llm.AutoConfig, "from_pretrained", read, raising=False)
    monkeypatch.setattr(llm.session_log, "log_llm_init", read)
    return llm


def test_a_plugin_config_refuses_draft_model_before_any_read(monkeypatch, tmp_path):
    """The gate: a config that names a refusing model source; the draft model does not load."""
    cfg = tmp_path / "plugins.json"
    cfg.write_text('{"version":1,"plugins":[{"name":"fx","path":"/nonexistent/libtnd_fx_ms_deny.so",'
                   '"kinds":["model_source"]}]}')
    monkeypatch.setenv("TND_PLUGIN_CONFIG", str(cfg))
    llm = _llm_that_fails_on_any_read(monkeypatch)
    with pytest.raises(RuntimeError) as e:
        llm.LLM("org/main", draft_model="org/draft")
    assert "draft_model='org/draft'" in str(e.value)
    assert str(cfg) in str(e.value)


def test_no_plugin_config_leaves_draft_model_alone(monkeypatch):
    """The default path: the check returns and start-up goes on to its first read."""
    monkeypatch.delenv("TND_PLUGIN_CONFIG", raising=False)
    llm = _llm_that_fails_on_any_read(monkeypatch)
    llm._refuse_draft_model_under_a_plugin_config("org/draft")
    with pytest.raises(AssertionError, match="a model read ran"):
        llm.LLM("org/main", draft_model="org/draft")


def test_a_plugin_config_without_draft_model_is_not_this_checks_business(monkeypatch):
    monkeypatch.setenv("TND_PLUGIN_CONFIG", "/etc/tnd/plugins.json")
    llm = _llm(monkeypatch)
    llm._refuse_draft_model_under_a_plugin_config(None)
    llm._refuse_draft_model_under_a_plugin_config("")
