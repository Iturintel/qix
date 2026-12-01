#!/usr/bin/env python3
"""Regenerate expected.json and parse_expected.json from the vendored reference encoder.

expected.json: DeepSeek-V4 prompts rendered by the encoder, tools included.
parse_expected.json: assistant turns the encoder renders, and what its parser reads back.

The C++ renderer (csrc/server/dsv4_chat.cpp) is a port of the render half of
docs/models/reference/deepseek-v4-flash/encoding_dsv4.py. tests/test_server_dsv4_chat.cpp
compares its output, string for string, with the `expected` field written here, so the
gtest needs no Python at run time.

Run from the repository root:

    python3 tests/fixtures/server_dsv4_chat/gen_expected.py

The encoder is imported by file path, never from an installed package, so the fixture
always reflects the vendored file (its sha256 is in docs/models/reference/deepseek-v4-flash/README.md).
"""
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
ENCODER = ROOT / "docs/models/reference/deepseek-v4-flash/encoding_dsv4.py"
OUT = pathlib.Path(__file__).resolve().parent / "expected.json"
PARSE_OUT = pathlib.Path(__file__).resolve().parent / "parse_expected.json"


def load_encoder():
    spec = importlib.util.spec_from_file_location("encoding_dsv4_vendored", ENCODER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SYS = {"role": "system", "content": "You are a helpful assistant."}
Q = {"role": "user", "content": "What is 17*23? Answer with just the number."}

# Request-level tools. Key order is deliberate: the renderer must
# print each schema in the client's order, as json.dumps does.
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get the weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        "name": "search", "description": "Web search — ünïcode 東京"}},
]
Q2 = {"role": "user", "content": "Weather in Paris for 3 days, then search 'café'."}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


ASSIST_CALL = {"role": "assistant", "content": "", "tool_calls": [
    call("call_1", "get_weather",
         '{"city": "Paris", "days": 3, "opts": {"unit": "c", "x": [1, 2.5, null, true]}}')]}
ASSIST_TWO = {"role": "assistant", "content": "Two lookups.",
              "reasoning_content": "Need weather and a search.",
              "tool_calls": [call("a", "get_weather", '{"city":"Paris"}'),
                             call("b", "search", '{"q": "café 東京"}')]}

# (name, messages, thinking_mode, drop_thinking, reasoning_effort[, tools])
CASES = [
    ("single_user", [Q], "chat", True, None),
    ("system_user", [SYS, Q], "chat", True, None),
    ("multi_turn", [SYS, Q, {"role": "assistant", "content": "391"},
                    {"role": "user", "content": "And 18*23?"}], "chat", True, None),
    ("ends_with_assistant", [Q, {"role": "assistant", "content": "391"}], "chat", True, None),
    ("thinking_single_user", [Q], "thinking", True, None),
    ("thinking_reasoning_dropped_before_last_user",
     [SYS, Q, {"role": "assistant", "content": "391", "reasoning_content": "17*23 = 340 + 51."},
      {"role": "user", "content": "And 18*23?"}], "thinking", True, None),
    ("thinking_reasoning_kept_after_last_user",
     [Q, {"role": "assistant", "content": "391", "reasoning_content": "17*23 = 340 + 51."}],
     "thinking", True, None),
    ("thinking_keep_all_reasoning",
     [Q, {"role": "assistant", "content": "391", "reasoning_content": "17*23 = 340 + 51."},
      {"role": "user", "content": "And 18*23?"}], "thinking", False, None),
    ("thinking_off_ignores_reasoning",
     [Q, {"role": "assistant", "content": "391", "reasoning_content": "17*23 = 340 + 51."},
      {"role": "user", "content": "And 18*23?"}], "chat", True, None),
    ("thinking_effort_max", [SYS, Q], "thinking", True, "max"),
    ("thinking_effort_high", [SYS, Q], "thinking", True, "high"),
    ("chat_effort_max_has_no_prefix", [SYS, Q], "chat", True, "max"),
    ("unicode", [{"role": "system", "content": "Réponds en français. 答えは日本語で。"},
                 {"role": "user", "content": "Ünïcødé ✓ — 𝔘 {braces} <｜not a token｜>\n\ttab"}],
     "chat", True, None),
    ("empty_system", [{"role": "system", "content": ""}, Q], "chat", True, None),
    ("null_assistant_content", [Q, {"role": "assistant", "content": None},
                                {"role": "user", "content": "again"}], "chat", True, None),
    ("adjacent_users_merge", [Q, {"role": "user", "content": "Second line."}], "chat", True, None),
    ("developer_dropped_in_thinking",
     [{"role": "developer", "content": "Be brief."}, Q,
      {"role": "assistant", "content": "391"}, {"role": "user", "content": "And 18*23?"}],
     "thinking", True, None),
    ("developer_kept_in_chat",
     [{"role": "developer", "content": "Be brief."}, Q], "chat", True, None),
    ("system_only", [SYS], "chat", True, None),
    ("latest_reminder", [Q, {"role": "latest_reminder", "content": "Today is 2026-11-25."}],
     "chat", True, None),
    # tools, assistant tool calls, tool results.
    ("tools_system_user", [SYS, Q2], "chat", True, None, TOOLS),
    ("tools_no_system_gets_one", [Q2], "chat", True, None, TOOLS),
    ("tools_system_not_first", [Q, SYS, Q2], "chat", True, None, TOOLS),
    ("tools_thinking_keeps_reasoning", [SYS, Q, {"role": "assistant", "content": "391",
     "reasoning_content": "340 + 51."}, Q2], "thinking", True, "max", TOOLS),
    ("tool_call_then_result", [SYS, Q2, ASSIST_CALL,
     {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21 C"}], "chat", True, None, TOOLS),
    ("results_sorted_by_call_order_then_user_text", [Q2, ASSIST_TWO,
     {"role": "tool", "tool_call_id": "b", "content": "café results"},
     {"role": "tool", "tool_call_id": "a", "content": "Sunny"},
     {"role": "user", "content": "Thanks, summarise."}], "thinking", True, None, TOOLS),
    ("tool_turns_without_request_tools_drop_thinking", [Q2, ASSIST_TWO,
     {"role": "tool", "tool_call_id": "a", "content": "Sunny"},
     {"role": "tool", "tool_call_id": "b", "content": "r"},
     {"role": "assistant", "content": "It is sunny.", "reasoning_content": "done"},
     {"role": "user", "content": "And tomorrow?"}], "thinking", True, None),
    ("arguments_not_json_and_empty", [Q2, {"role": "assistant", "content": None, "tool_calls": [
        call("x", "search", "not json"), call("y", "get_weather", "{}")]},
     {"role": "tool", "tool_call_id": "x", "content": None},
     {"role": "tool", "tool_call_id": "y"}], "chat", True, None, TOOLS),
    ("tool_result_parts", [Q2, ASSIST_CALL, {"role": "tool", "tool_call_id": "call_1", "content": [
        {"type": "text", "text": "line 1"}, {"type": "image_url", "image_url": {"url": "u"}},
        {"type": "text", "text": "line 2"}, {"type": "text"}]}], "chat", True, None, TOOLS),
    ("tool_result_first_and_after_user", [
        {"role": "tool", "tool_call_id": "z", "content": "orphan"}, Q,
        {"role": "tool", "tool_call_id": "z", "content": "after user"}], "chat", True, None),
    ("tool_call_result_generation_thinking", [SYS, Q2, ASSIST_CALL,
     {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}], "thinking", True, None, TOOLS),
]

# Parse round trip: the reference renders an assistant turn; the completion is
# the rendered prompt past the generation prompt (what the model would write,
# EOS included); parse_message_from_completion_text gives the expected fields.
PARSE_CASES = [
    ("one_call_chat", "chat", ASSIST_CALL),
    ("two_calls_with_text_thinking", "thinking", ASSIST_TWO),
    ("text_only_chat", "chat", {"role": "assistant", "content": "It is sunny in Paris."}),
    ("text_only_thinking", "thinking",
     {"role": "assistant", "content": "391", "reasoning_content": "17*23"}),
    ("typed_values", "chat", {"role": "assistant", "content": "", "tool_calls": [
        call("t", "f", '{"s": "a \\"quoted\\" \\n line <b>", "n": -1.5e3, "b": false, '
                       '"z": null, "l": [1, "two", {"k": "v"}], "o": {"y": 1, "x": "é"}}')]}),
    ("no_arguments_and_unicode_name", "thinking", {"role": "assistant", "content": "",
     "reasoning_content": "", "tool_calls": [call("u", "天气", "{}"),
                                             call("v", "get_weather", '{"city": "東京"}')]}),
]


def attach_tools(messages, tools):
    """vllm/tokenizers/deepseek_v4.py: request tools attach to the first system
    message; one is put first when there is none. The reference encoder reads
    tools only from a message, so this one step follows vLLM."""
    messages = [dict(m) for m in messages]
    idx = next((i for i, m in enumerate(messages) if m.get("role") == "system"), None)
    if idx is None:
        messages.insert(0, {"role": "system"})
        idx = 0
    messages[idx]["tools"] = tools
    return messages


def main() -> int:
    enc = load_encoder()
    out = []
    for name, messages, mode, drop, effort, *rest in CASES:
        tools = rest[0] if rest else None
        to_encode = attach_tools(messages, tools) if tools else messages
        expected = enc.encode_messages(to_encode, thinking_mode=mode, drop_thinking=drop,
                                       reasoning_effort=effort)
        out.append({"name": name, "messages": messages, "tools": tools, "thinking_mode": mode,
                    "drop_thinking": drop, "reasoning_effort": effort, "expected": expected})
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} cases to {OUT.relative_to(ROOT)}")

    parsed = []
    for name, mode, assistant in PARSE_CASES:
        user = {"role": "user", "content": "go"}
        prefix = enc.encode_messages([user], thinking_mode=mode)
        full = enc.encode_messages([user, assistant], thinking_mode=mode)
        assert full.startswith(prefix), name
        completion = full[len(prefix):]
        msg = enc.parse_message_from_completion_text(completion, thinking_mode=mode)
        parsed.append({"name": name, "thinking_mode": mode, "completion": completion,
                       "content": msg["content"], "reasoning_content": msg["reasoning_content"],
                       "tool_calls": [{"name": c["function"]["name"],
                                       "arguments": c["function"]["arguments"]}
                                      for c in msg["tool_calls"]]})
    PARSE_OUT.write_text(json.dumps(parsed, ensure_ascii=False, indent=1) + "\n",
                         encoding="utf-8")
    print(f"wrote {len(parsed)} cases to {PARSE_OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
