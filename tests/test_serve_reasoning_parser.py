"""`--reasoning-parser`: the flag reaches the C++ server's reasoning split.

The split itself, and `chat_template_kwargs` reaching the Jinja template, are C++
(tests/test_server_think_split.cpp). A fake server stands in for `_tnd_server.Server`.
"""
import logging

import pytest

from tnd.serve import REASONING_PARSER_CHOICES, apply_reasoning_parser, build_arg_parser


class _FakeServer:
    def __init__(self):
        self.names = []

    def set_reasoning_parser(self, name):
        self.names.append(name)
        return "split " + name


def test_the_flag_defaults_to_auto_and_takes_vllm_names():
    p = build_arg_parser()
    assert p.parse_args(["--model", "m"]).reasoning_parser == "auto"
    for name in REASONING_PARSER_CHOICES:
        assert p.parse_args(["--model", "m", "--reasoning-parser", name]).reasoning_parser == name
    with pytest.raises(SystemExit):
        p.parse_args(["--model", "m", "--reasoning-parser", "granite"])


def test_auto_leaves_the_server_choice_and_an_override_reaches_the_server():
    srv = _FakeServer()
    assert apply_reasoning_parser(srv, "auto") is None
    assert srv.names == []
    for name in ("think", "qwen3", "deepseek_r1", "none"):
        assert apply_reasoning_parser(srv, name) == "split " + name
    assert srv.names == ["think", "qwen3", "deepseek_r1", "none"]


def test_an_older_server_without_the_setter_says_an_override_was_not_applied(caplog):
    with caplog.at_level(logging.WARNING, logger="tnd.serve"):
        assert apply_reasoning_parser(object(), "auto") is None
        assert not caplog.records
        assert apply_reasoning_parser(object(), "none") is None
    assert any("not applied" in r.getMessage() for r in caplog.records)
