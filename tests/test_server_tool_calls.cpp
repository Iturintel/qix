// Tool calls on /v1/chat/completions, plain and streamed.
//
// Five groups, all GPU-free:
//   ToolStream.*          a streamed reply split at every byte gives the
//                         non-streaming content and arguments
//   Schema.Tool*          the request fields and their 400 cases
//   ChatTemplate.*Tool*   the tools array and tool messages reach the template
//   ToolParser.*          the Hermes and Harmony parsers, whole-text and growing-text
//   ToolCallsHttpTest.*   a real HttpServer and ServeLoop whose stub forward is
//                         scripted to emit a Hermes tool call; the AStream*
//                         cases read the SSE chunks
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "csrc/server/tnd_httplib.h"
#include <nlohmann/json.hpp>

#include "csrc/server/chat_template.h"
#include "csrc/server/http_server.h"
#include "csrc/server/openai_schema.h"
#include "csrc/server/serve_loop.h"
#include "csrc/server/tool_calls.h"
#include "csrc/tokenize/tokenizer.h"

using namespace tnd::server;
using nlohmann::json;
using ojson = nlohmann::ordered_json;

namespace {

// A small Hermes-style chat template written for this test. It prints the
// tools as JSON, tells the model to answer inside <tool_call> tags, and prints
// an assistant turn's tool_calls and a tool turn's tool_call_id.
const char kHermesTemplate[] =
    "{%- if tools %}<|im_start|>system\n<tools>"
    "{%- for tool in tools %}\n{{ tool | tojson }}{%- endfor %}\n</tools>\n"
    "Answer with <tool_call>{\"name\": NAME, \"arguments\": ARGS}</tool_call><|im_end|>\n"
    "{%- endif %}"
    "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}"
    "{%- if m.tool_calls %}{%- for tc in m.tool_calls %}"
    "\n<tool_call>\n{\"name\": \"{{ tc.function.name }}\", \"arguments\": "
    "{{ tc.function.arguments | tojson }}}\n</tool_call>{%- endfor %}{%- endif %}"
    "{%- if m.tool_call_id %} [answers {{ m.tool_call_id }}]{%- endif %}<|im_end|>\n"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}";

// A template with no tool support at all.
const char kPlainTemplate[] =
    "{%- for m in messages %}<|{{ m.role }}|>\n{{ m.content }}\n{%- endfor %}<|assistant|>\n";

const char kWeatherTool[] =
    "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
    "\"description\":\"Weather for a city\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}";

std::string body_with(const std::string& extra) {
  return std::string("{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]") +
         extra + "}";
}
std::string tools_field() { return std::string(",\"tools\":[") + kWeatherTool + "]"; }

}  // namespace

// --- Schema -----------------------------------------------------------------

TEST(Schema, ToolsDefaultToAutoAndKeepTheClientsKeyOrder) {
  auto r = ChatCompletionRequest::from_json(body_with(tools_field()));
  ASSERT_TRUE(r.tools.is_array());
  EXPECT_EQ(r.tool_choice, ToolChoice::kAuto);
  EXPECT_TRUE(r.parallel_tool_calls);
  EXPECT_TRUE(r.tools_active());
  // "type" was sent before "function"; a sorted parse would print it after.
  const std::string dumped = r.tools.dump();
  EXPECT_LT(dumped.find("\"type\""), dumped.find("\"function\""));
  EXPECT_LT(dumped.find("\"name\""), dumped.find("\"description\""));
}

TEST(Schema, ToolChoiceWithoutToolsFollowsVllm) {
  // No tools: absent and "auto" are both "none"; anything else is an error.
  EXPECT_EQ(ChatCompletionRequest::from_json(body_with("")).tool_choice, ToolChoice::kNone);
  auto r = ChatCompletionRequest::from_json(body_with(",\"tool_choice\":\"auto\""));
  EXPECT_EQ(r.tool_choice, ToolChoice::kNone);
  EXPECT_FALSE(r.tools_active());
  EXPECT_THROW(ChatCompletionRequest::from_json(body_with(",\"tool_choice\":\"required\"")),
               std::invalid_argument);
  // An empty tools array is "no tools".
  r = ChatCompletionRequest::from_json(body_with(",\"tools\":[]"));
  EXPECT_TRUE(r.tools.is_null());
  EXPECT_EQ(r.tool_choice, ToolChoice::kNone);
}

TEST(Schema, ToolChoiceValues) {
  auto r = ChatCompletionRequest::from_json(body_with(tools_field() + ",\"tool_choice\":\"none\""));
  EXPECT_EQ(r.tool_choice, ToolChoice::kNone);
  EXPECT_FALSE(r.tools_active());
  r = ChatCompletionRequest::from_json(body_with(tools_field() + ",\"tool_choice\":\"required\""));
  EXPECT_EQ(r.tool_choice, ToolChoice::kRequired);
  r = ChatCompletionRequest::from_json(body_with(
      tools_field() +
      ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}"));
  EXPECT_EQ(r.tool_choice, ToolChoice::kNamed);
  EXPECT_EQ(r.tool_choice_name, "get_weather");
  // A named function that is not in `tools`, and an unknown string.
  EXPECT_THROW(ChatCompletionRequest::from_json(body_with(
                   tools_field() +
                   ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"nope\"}}")),
               std::invalid_argument);
  EXPECT_THROW(
      ChatCompletionRequest::from_json(body_with(tools_field() + ",\"tool_choice\":\"always\"")),
      std::invalid_argument);
}

TEST(Schema, ToolMalformedShapesThrow) {
  for (const char* extra : {
           ",\"tools\":{\"type\":\"function\"}",                       // not an array
           ",\"tools\":[\"get_weather\"]",                             // entry not an object
           ",\"tools\":[{\"type\":\"function\"}]",                     // no function
           ",\"tools\":[{\"type\":\"function\",\"function\":{}}]",     // no name
           ",\"tools\":[{\"type\":\"retrieval\",\"function\":{\"name\":\"f\"}}]",
           ",\"tools\":[{\"function\":{\"name\":\"f\",\"parameters\":[1]}}]",
           ",\"parallel_tool_calls\":\"yes\"",
       }) {
    EXPECT_THROW(ChatCompletionRequest::from_json(body_with(extra)), std::invalid_argument)
        << extra;
  }
}

TEST(Schema, ToolParallelFalseIsRead) {
  auto r = ChatCompletionRequest::from_json(
      body_with(tools_field() + ",\"parallel_tool_calls\":false"));
  EXPECT_FALSE(r.parallel_tool_calls);
}

TEST(Schema, ToolCallsOfAnAssistantMessageGetObjectArguments) {
  const std::string body =
      "{\"messages\":["
      "{\"role\":\"user\",\"content\":\"weather?\"},"
      "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
      "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
      "\"arguments\":\"{\\\"city\\\": \\\"Paris\\\"}\"}},"
      "{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
      "\"arguments\":\"{not json\"}}]},"
      "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"name\":\"get_weather\","
      "\"content\":[{\"type\":\"text\",\"text\":\"18C\"},{\"type\":\"text\",\"text\":\"sunny\"}]}]}";
  auto r = ChatCompletionRequest::from_json(body);
  ASSERT_EQ(r.messages.size(), 3u);
  EXPECT_FALSE(r.messages[0].has_tool_fields());
  const ojson& tc = r.messages[1].tool_calls;
  ASSERT_TRUE(tc.is_array());
  ASSERT_EQ(tc.size(), 2u);
  EXPECT_EQ(tc[0]["id"], "c1");
  EXPECT_TRUE(tc[0]["function"]["arguments"].is_object());
  EXPECT_EQ(tc[0]["function"]["arguments"]["city"], "Paris");
  // A malformed arguments string in the history becomes {} (vLLM), not a 400.
  EXPECT_TRUE(tc[1]["function"]["arguments"].is_object());
  EXPECT_TRUE(tc[1]["function"]["arguments"].empty());
  EXPECT_EQ(r.messages[2].tool_call_id, "c1");
  EXPECT_EQ(r.messages[2].name, "get_weather");
  EXPECT_EQ(r.messages[2].content, "18C\nsunny");
}

TEST(Schema, ToolCallsOfTheWrongShapeThrow) {
  for (const char* tc : {"\"c1\"", "[\"c1\"]", "[{\"type\":\"function\"}]",
                         "[{\"type\":\"other\",\"function\":{\"name\":\"f\"}}]"}) {
    const std::string body = std::string("{\"messages\":[{\"role\":\"assistant\",\"content\":\"\","
                                         "\"tool_calls\":") + tc + "}]}";
    EXPECT_THROW(ChatCompletionRequest::from_json(body), std::invalid_argument) << tc;
  }
}

TEST(Schema, ToolResponseShape) {
  std::vector<ParsedToolCall> calls = {{"get_weather", "{\"city\": \"Paris\"}"}};
  const ojson tc = tool_calls_json(calls, /*parallel=*/true);
  const ojson j = full_chat_tool_response("chatcmpl-1", "m", "", tc, "tool_calls", 5, 7);
  const auto& msg = j["choices"][0]["message"];
  EXPECT_TRUE(msg["content"].is_null());
  EXPECT_EQ(msg["role"], "assistant");
  ASSERT_EQ(msg["tool_calls"].size(), 1u);
  EXPECT_EQ(msg["tool_calls"][0]["type"], "function");
  EXPECT_EQ(msg["tool_calls"][0]["function"]["name"], "get_weather");
  // `arguments` is a JSON STRING, not an object.
  ASSERT_TRUE(msg["tool_calls"][0]["function"]["arguments"].is_string());
  EXPECT_EQ(msg["tool_calls"][0]["function"]["arguments"], "{\"city\": \"Paris\"}");
  EXPECT_EQ(j["choices"][0]["finish_reason"], "tool_calls");
  EXPECT_EQ(j["usage"]["total_tokens"], 12);
  // Text beside the calls stays a string.
  const ojson k = full_chat_tool_response("chatcmpl-1", "m", "Checking.", tc, "tool_calls", 1, 1);
  EXPECT_EQ(k["choices"][0]["message"]["content"], "Checking.");
}

// --- Render -----------------------------------------------------------------

TEST(ChatTemplate, ToolsReachTheTemplate) {
  ChatTemplate ct(kHermesTemplate);
  auto r = ChatCompletionRequest::from_json(body_with(tools_field()));
  const std::string with_tools = ct.apply(r.messages, r.tools, true);
  EXPECT_NE(with_tools.find("<tools>"), std::string::npos) << with_tools;
  EXPECT_NE(with_tools.find("get_weather"), std::string::npos) << with_tools;
  EXPECT_NE(with_tools.find("Weather for a city"), std::string::npos) << with_tools;
  EXPECT_NE(with_tools.find("<|im_start|>user\nhi"), std::string::npos) << with_tools;
  // Null tools: the two-argument form, byte for byte, and no tool text.
  const std::string without = ct.apply(r.messages, ojson(), true);
  EXPECT_EQ(without, ct.apply(r.messages, true));
  EXPECT_EQ(without.find("<tools>"), std::string::npos);
}

TEST(ChatTemplate, ToolMessagesReachTheTemplate) {
  ChatTemplate ct(kHermesTemplate);
  const std::string body =
      "{\"messages\":["
      "{\"role\":\"user\",\"content\":\"weather?\"},"
      "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":["
      "{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
      "\"arguments\":\"{\\\"city\\\": \\\"Paris\\\"}\"}}]},"
      "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"18C\"}]}";
  auto r = ChatCompletionRequest::from_json(body);
  const std::string out = ct.apply(r.messages, r.tools, true);
  // The assistant turn's call, with its arguments printed as a JSON object
  // (not as a quoted string), and the tool turn's id.
  EXPECT_NE(out.find("\"name\": \"get_weather\""), std::string::npos) << out;
  EXPECT_NE(out.find("\"city\""), std::string::npos) << out;
  EXPECT_EQ(out.find("\\\"city\\\""), std::string::npos) << out;
  EXPECT_NE(out.find("18C [answers c1]"), std::string::npos) << out;
}

TEST(ChatTemplate, ATemplateWithoutToolSupportGetsNoInjectedToolPrompt) {
  // minja would otherwise write its own generic tool prompt into the system turn.
  ChatTemplate ct(kPlainTemplate);
  auto r = ChatCompletionRequest::from_json(body_with(tools_field()));
  const std::string out = ct.apply(r.messages, r.tools, true);
  EXPECT_EQ(out.find("get_weather"), std::string::npos) << out;
  EXPECT_NE(out.find("hi"), std::string::npos) << out;
}

// --- Parser -----------------------------------------------------------------

TEST(ToolParser, FormatComesFromTheTemplateAndTheTokenizer) {
  EXPECT_EQ(detect_tool_format(false, kHermesTemplate), ToolFormat::kHermes);
  EXPECT_EQ(detect_tool_format(false, kPlainTemplate), ToolFormat::kNone);
  EXPECT_EQ(detect_tool_format(false, ""), ToolFormat::kNone);
  EXPECT_EQ(detect_tool_format(true, kPlainTemplate), ToolFormat::kHarmony);
  // The tags alone are not Hermes. Qwen3-Coder's template puts an XML body
  // between them and GLM-4.6's puts arg_key/arg_value pairs: no known format,
  // so a tools request gets the 400 and not a 200 with markup as content.
  // The lines are the marker lines of those two template sources.
  const char kQwen3Coder[] =
      "{{- '<tool_call>\\n<function=example_function_name>\\n<parameter=example_parameter_1>"
      "\\nvalue_1\\n</parameter>\\n</function>\\n</tool_call>' }}"
      "{{- '\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}"
      "{{- '</function>\\n</tool_call>' }}";
  const char kGlm46[] =
      "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n"
      "<arg_value>{arg-value-1}</arg_value>\n</tool_call>"
      "{{ '\\n<tool_call>' + tc.name }}{% set _args = tc.arguments or {} %}</tool_call>";
  EXPECT_EQ(detect_tool_format(false, kQwen3Coder), ToolFormat::kNone);
  EXPECT_EQ(detect_tool_format(false, kGlm46), ToolFormat::kNone);
  // Tags with no JSON body shown: not Hermes either.
  EXPECT_EQ(detect_tool_format(false, "<tool_call>{{ x }}</tool_call>"), ToolFormat::kNone);
  // Qwen3's own lines: escaped quotes in one string, plain quotes in another.
  EXPECT_EQ(detect_tool_format(
                false,
                "{{- \"<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": "
                "<args-json-object>}\\n</tool_call>\" }}"),
            ToolFormat::kHermes);
  EXPECT_EQ(detect_tool_format(false,
                               "{{- '<tool_call>\\n{\"name\": \"' }}{{- tool_call.name }}"
                               "{{- '\", \"arguments\": ' }}{{- '}\\n</tool_call>' }}"),
            ToolFormat::kHermes);
  EXPECT_EQ(make_tool_call_parser(ToolFormat::kNone), nullptr);
}

TEST(ToolParser, OneHermesCall) {
  const auto r = parse_tool_calls(
      ToolFormat::kHermes,
      "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>");
  ASSERT_EQ(r.calls.size(), 1u);
  EXPECT_EQ(r.calls[0].name, "get_weather");
  EXPECT_EQ(r.calls[0].arguments, "{\"city\": \"Paris\"}");
  EXPECT_EQ(r.content, "");
}

TEST(ToolParser, TwoHermesCallsAndPythonSeparators) {
  // Compact JSON from the model comes back with Python's ", " and ": ", in the
  // model's key order (z before a), as vLLM's json.dumps returns it.
  const auto r = parse_tool_calls(
      ToolFormat::kHermes,
      "<tool_call>{\"name\":\"a\",\"arguments\":{\"z\":1,\"a\":[1,2,{\"k\":null}]}}</tool_call>\n"
      "<tool_call>{\"name\":\"b\",\"arguments\":{}}</tool_call>");
  ASSERT_EQ(r.calls.size(), 2u);
  EXPECT_EQ(r.calls[0].name, "a");
  EXPECT_EQ(r.calls[0].arguments, "{\"z\": 1, \"a\": [1, 2, {\"k\": null}]}");
  EXPECT_EQ(r.calls[1].name, "b");
  EXPECT_EQ(r.calls[1].arguments, "{}");
}

TEST(ToolParser, TextBeforeACallIsContent) {
  const auto r = parse_tool_calls(
      ToolFormat::kHermes,
      "Let me check.\n<tool_call>{\"name\": \"f\", \"arguments\": {\"x\": 1}}</tool_call>");
  ASSERT_EQ(r.calls.size(), 1u);
  EXPECT_EQ(r.content, "Let me check.\n");
}

TEST(ToolParser, MalformedJsonInsideACallIsReturnedAsContent) {
  for (const char* text : {
           "<tool_call>{\"name\": \"f\", \"arguments\": {\"x\": </tool_call>",  // broken JSON
           "<tool_call>not json at all</tool_call>",
           "<tool_call>{\"arguments\": {}}</tool_call>",                        // no name
           "<tool_call>{\"name\": 7, \"arguments\": {}}</tool_call>",           // name not a string
           "<tool_call>{\"name\": \"f\"}</tool_call>",                          // no arguments
           "<tool_call>",                                                         // nothing after the tag
           // one good call and one bad: all or nothing
           "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call><tool_call>{oops</tool_call>",
       }) {
    ToolParseResult r;
    ASSERT_NO_THROW(r = parse_tool_calls(ToolFormat::kHermes, text)) << text;
    EXPECT_TRUE(r.calls.empty()) << text;
    EXPECT_EQ(r.content, text);
  }
  // No tag at all: plain content.
  const auto plain = parse_tool_calls(ToolFormat::kHermes, "just text");
  EXPECT_TRUE(plain.calls.empty());
  EXPECT_EQ(plain.content, "just text");
}

TEST(ToolParser, AnUnterminatedLastCallStillParses) {
  // A reply cut before </tool_call> whose JSON is complete (vLLM's second
  // regex alternative).
  const auto r = parse_tool_calls(ToolFormat::kHermes,
                                  "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}");
  ASSERT_EQ(r.calls.size(), 1u);
  EXPECT_EQ(r.calls[0].arguments, "{\"x\": 1}");
}

TEST(ToolParser, HarmonyCommentaryCallToAFunction) {
  const std::string text =
      "<|channel|>analysis<|message|>Need the weather.<|end|>"
      "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json"
      "<|message|>{\"city\":\"Paris\"}<|call|>";
  const auto r = parse_tool_calls(ToolFormat::kHarmony, text);
  ASSERT_EQ(r.calls.size(), 1u);
  EXPECT_EQ(r.calls[0].name, "get_weather");
  EXPECT_EQ(r.calls[0].arguments, "{\"city\":\"Paris\"}");  // verbatim
  EXPECT_EQ(r.content, "");
  // A final-channel answer has no call; a commentary message to no function is not one.
  const auto f = parse_tool_calls(
      ToolFormat::kHarmony,
      "<|channel|>commentary<|message|>Working on it.<|end|>"
      "<|start|>assistant<|channel|>final<|message|>Done.<|return|>");
  EXPECT_TRUE(f.calls.empty());
  EXPECT_EQ(f.content, "Done.");
}

namespace {
// Feed `text` to a fresh parser `step` bytes at a time and collect the events.
std::vector<ToolParseEvent> feed_in_steps(ToolFormat f, const std::string& text, size_t step) {
  auto p = make_tool_call_parser(f);
  std::vector<ToolParseEvent> all;
  for (size_t n = step; n < text.size(); n += step) {
    auto ev = p->feed(text.substr(0, n), false);
    all.insert(all.end(), ev.begin(), ev.end());
  }
  auto ev = p->feed(text, true);
  all.insert(all.end(), ev.begin(), ev.end());
  return all;
}

// Fold events back into content and calls.
ToolParseResult fold(const std::vector<ToolParseEvent>& ev, int* ends = nullptr) {
  ToolParseResult r;
  int n_end = 0;
  for (const auto& e : ev) {
    switch (e.kind) {
      case ToolParseEvent::kText: r.content += e.text; break;
      case ToolParseEvent::kCallStart:
        EXPECT_EQ(e.index, static_cast<int>(r.calls.size()));
        r.calls.push_back({e.text, ""});
        break;
      case ToolParseEvent::kCallArgs:
        EXPECT_EQ(e.index, static_cast<int>(r.calls.size()) - 1);
        if (!r.calls.empty()) r.calls.back().arguments += e.text;
        break;
      case ToolParseEvent::kCallEnd: ++n_end; break;
    }
  }
  if (ends) *ends = n_end;
  return r;
}
}  // namespace

TEST(ToolParser, GrowingTextReportsTheSameCallsAsTheWholeText) {
  const std::string text =
      "I will look.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": "
      "\"Par}is\", \"n\": [1, 2]}}\n</tool_call>\n<tool_call>{\"name\": \"b\", \"arguments\": "
      "{}}</tool_call>";
  const ToolParseResult whole = parse_tool_calls(ToolFormat::kHermes, text);
  ASSERT_EQ(whole.calls.size(), 2u);
  for (size_t step : {size_t(1), size_t(3), size_t(7), text.size()}) {
    int ends = 0;
    const ToolParseResult r = fold(feed_in_steps(ToolFormat::kHermes, text, step), &ends);
    ASSERT_EQ(r.calls.size(), 2u) << "step " << step;
    EXPECT_EQ(ends, 2) << "step " << step;
    for (size_t i = 0; i < 2; ++i) {
      EXPECT_EQ(r.calls[i].name, whole.calls[i].name);
      // Byte-equal to the whole-text answer, not only equal as JSON.
      EXPECT_EQ(r.calls[i].arguments, whole.calls[i].arguments) << "step " << step;
    }
    // Content: the text before the first call. The newline between the calls
    // is dropped, as the whole-text parse drops it.
    EXPECT_EQ(r.content, whole.content) << "step " << step;
    EXPECT_EQ(r.content, "I will look.\n");
  }
}

TEST(ToolParser, GrowingTextHoldsBackAPartialTagAndNeverRetracts) {
  auto p = make_tool_call_parser(ToolFormat::kHermes);
  auto ev = p->feed("Hello <tool", false);
  ASSERT_EQ(ev.size(), 1u);
  EXPECT_EQ(ev[0].text, "Hello ");  // "<tool" may be the start of <tool_call>
  // It was not a tag: the held bytes come out with what follows.
  ev = p->feed("Hello <tools are fun", true);
  ASSERT_EQ(ev.size(), 1u);
  EXPECT_EQ(ev[0].kind, ToolParseEvent::kText);
  EXPECT_EQ(ev[0].text, "<tools are fun");
}

TEST(ToolParser, GrowingTextGivesAMalformedCallBackAsText) {
  const std::string text = "x<tool_call>not json</tool_call>y";
  for (size_t step : {size_t(1), size_t(5)}) {
    const ToolParseResult r = fold(feed_in_steps(ToolFormat::kHermes, text, step));
    EXPECT_TRUE(r.calls.empty());
    EXPECT_EQ(r.content, text) << "step " << step;
  }
}

TEST(ToolParser, HarmonyRecipientBeforeTheChannel) {
  // The form the gpt-oss chat template writes for a call in the history: the
  // recipient after the role, and `json` after the channel name with no
  // <|constrain|>. The model is prompted with it and can answer in it.
  const std::string call =
      " to=functions.get_weather<|channel|>commentary json<|message|>{\"city\":\"Paris\"}";
  for (const std::string& text :
       {call + "<|call|>", call,
        "<|channel|>analysis<|message|>think<|end|><|start|>assistant" + call + "<|call|>",
        std::string("<|channel|>commentary json to=functions.get_weather<|message|>"
                    "{\"city\":\"Paris\"}<|call|>")}) {
    const auto r = parse_tool_calls(ToolFormat::kHarmony, text);
    ASSERT_EQ(r.calls.size(), 1u) << text;
    EXPECT_EQ(r.calls[0].name, "get_weather");
    EXPECT_EQ(r.calls[0].arguments, "{\"city\":\"Paris\"}");
    EXPECT_EQ(r.content, "");
    const ToolParseResult g = fold(feed_in_steps(ToolFormat::kHarmony, text, 3));
    ASSERT_EQ(g.calls.size(), 1u) << text;
    EXPECT_EQ(g.calls[0].arguments, "{\"city\":\"Paris\"}");
  }
}

TEST(ToolParser, GrowingHarmonyText) {
  const std::string text =
      "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>"
      "{\"city\":\"Paris\"}<|call|>";
  for (size_t step : {size_t(1), size_t(4)}) {
    int ends = 0;
    const ToolParseResult r = fold(feed_in_steps(ToolFormat::kHarmony, text, step), &ends);
    ASSERT_EQ(r.calls.size(), 1u) << "step " << step;
    EXPECT_EQ(r.calls[0].name, "get_weather");
    EXPECT_EQ(r.calls[0].arguments, "{\"city\":\"Paris\"}") << "step " << step;
    EXPECT_EQ(ends, 1);
  }
}

TEST(ToolParser, IdsParallelAndSpecialTexts) {
  const std::regex id_re("^chatcmpl-tool-[0-9a-f]{16}$");
  const std::string a = make_tool_call_id(), b = make_tool_call_id();
  EXPECT_TRUE(std::regex_match(a, id_re)) << a;
  EXPECT_NE(a, b);
  std::vector<ParsedToolCall> calls = {{"a", "{}"}, {"b", "{}"}};
  EXPECT_EQ(tool_calls_json(calls, true).size(), 2u);
  const ojson first = tool_calls_json(calls, /*parallel=*/false);
  ASSERT_EQ(first.size(), 1u);
  EXPECT_EQ(first[0]["function"]["name"], "a");
  std::string s = "<|im_start|>Hi<tool_call><|im_end|>";
  strip_special_texts(s, {"<|im_start|>", "<|im_end|>", "<tool_call>"}, {"<tool_call>"});
  EXPECT_EQ(s, "Hi<tool_call>");
}

TEST(ToolParser, RequestsTheServerCannotServeThrow) {
  auto auto_req = ChatCompletionRequest::from_json(body_with(tools_field()));
  EXPECT_NO_THROW(check_tool_request(auto_req, ToolFormat::kHermes));
  EXPECT_NO_THROW(check_tool_request(auto_req, ToolFormat::kHarmony));
  EXPECT_THROW(check_tool_request(auto_req, ToolFormat::kNone), std::invalid_argument);
  auto required =
      ChatCompletionRequest::from_json(body_with(tools_field() + ",\"tool_choice\":\"required\""));
  // A forced choice is served through a grammar on a Hermes model
  // (tests/test_server_tool_choice.cpp); a Harmony model still refuses it here.
  EXPECT_NO_THROW(check_tool_request(required, ToolFormat::kHermes));
  EXPECT_THROW(check_tool_request(required, ToolFormat::kHarmony), std::invalid_argument);
  // A streamed request with tools is served.
  auto streamed = ChatCompletionRequest::from_json(body_with(tools_field() + ",\"stream\":true"));
  EXPECT_NO_THROW(check_tool_request(streamed, ToolFormat::kHermes));
  auto streamed_required = ChatCompletionRequest::from_json(
      body_with(tools_field() + ",\"stream\":true,\"tool_choice\":\"required\""));
  EXPECT_NO_THROW(check_tool_request(streamed_required, ToolFormat::kHermes));
  // Not active: no tools, or tool_choice "none". Never refused, any format, streamed or not.
  auto none = ChatCompletionRequest::from_json(
      body_with(tools_field() + ",\"tool_choice\":\"none\",\"stream\":true"));
  EXPECT_NO_THROW(check_tool_request(none, ToolFormat::kNone));
  EXPECT_NO_THROW(check_tool_request(ChatCompletionRequest::from_json(body_with("")),
                                     ToolFormat::kNone));
}

// --- ToolStream: the streamed route against the non-streaming route

namespace {

// What a client holds after it has read every chunk of one stream.
struct Streamed {
  std::string content;
  std::vector<ParsedToolCall> calls;
  std::vector<std::string> ids;
  bool calls_sent = false;
};

// Adds one chunk's delta to `out`, the way an OpenAI client accumulates it.
void accumulate(const ToolStreamDelta& d, Streamed* out) {
  out->content += d.content;
  if (d.tool_calls.is_null()) return;
  ASSERT_TRUE(d.tool_calls.is_array());
  ASSERT_FALSE(d.tool_calls.empty());
  for (const json& e : d.tool_calls) {
    ASSERT_TRUE(e.contains("index"));
    const size_t i = e["index"].get<size_t>();
    if (e.contains("id")) {
      // A call's first entry: id, type and name; no arguments key (vLLM).
      ASSERT_EQ(i, out->calls.size());
      EXPECT_EQ(e["type"], "function");
      EXPECT_EQ(e["function"].size(), 1u);
      out->ids.push_back(e["id"].get<std::string>());
      out->calls.push_back({e["function"]["name"].get<std::string>(), ""});
    } else {
      // An arguments entry: index and the fragment only.
      ASSERT_LT(i, out->calls.size());
      EXPECT_EQ(e.size(), 2u);
      EXPECT_EQ(e["function"].size(), 1u);
      out->calls[i].arguments += e["function"]["arguments"].get<std::string>();
    }
  }
}

// Streams `text` in the given pieces and checks, after every piece, that the
// content sent so far is a prefix of the non-streaming content: no byte of a
// tool marker is ever sent as content.
Streamed stream_pieces(ToolFormat f, const std::vector<std::string>& pieces,
                       const std::string& whole_content) {
  ToolStream ts(f, /*parallel=*/true, nullptr);
  Streamed out;
  for (const std::string& piece : pieces) {
    accumulate(ts.push(piece, false), &out);
    EXPECT_EQ(whole_content.compare(0, out.content.size(), out.content), 0)
        << "sent content that is not in the reply's content: " << out.content;
  }
  accumulate(ts.push("", true), &out);
  out.calls_sent = ts.calls_sent();
  return out;
}

// The ticket's given decision 3: the same scripted reply through both routes,
// split in two at every byte boundary in turn, then one byte at a time.
void expect_stream_equals_whole(ToolFormat f, const std::string& text) {
  const ToolParseResult whole = parse_tool_calls(f, text);
  std::vector<std::vector<std::string>> splits;
  for (size_t k = 0; k <= text.size(); ++k) splits.push_back({text.substr(0, k), text.substr(k)});
  std::vector<std::string> bytes;
  for (char c : text) bytes.push_back(std::string(1, c));
  splits.push_back(bytes);
  for (size_t n = 0; n < splits.size(); ++n) {
    SCOPED_TRACE("split " + std::to_string(n) + " of " + text);
    const Streamed got = stream_pieces(f, splits[n], whole.content);
    EXPECT_EQ(got.content, whole.content);
    ASSERT_EQ(got.calls.size(), whole.calls.size());
    for (size_t i = 0; i < whole.calls.size(); ++i) {
      EXPECT_EQ(got.calls[i].name, whole.calls[i].name);
      EXPECT_EQ(got.calls[i].arguments, whole.calls[i].arguments);  // byte for byte
      EXPECT_TRUE(std::regex_match(got.ids[i], std::regex("^chatcmpl-tool-[0-9a-f]{16}$")));
    }
    EXPECT_EQ(got.calls_sent, !whole.calls.empty());
  }
}

}  // namespace

TEST(ToolStream, EveryByteSplitOfAHermesReplyGivesTheNonStreamingArguments) {
  // Compact JSON, an escape, UTF-8, a `<` and a `}` inside a string, nested
  // values: the non-streaming route re-serialises all of it, so must the stream.
  const std::string two =
      "I will <look>.\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":"
      "\"Par}is \\u00e9 \xc3\xa9 </tool\",\"n\":[1,2.50,{\"a\":null}]}}\n</tool_call>\n"
      "<tool_call>{\"arguments\": {}, \"name\": \"b\"}</tool_call>";
  ASSERT_EQ(parse_tool_calls(ToolFormat::kHermes, two).calls.size(), 2u);
  EXPECT_EQ(parse_tool_calls(ToolFormat::kHermes, two).calls[0].arguments,
            "{\"city\": \"Par}is \xc3\xa9 \xc3\xa9 </tool\", \"n\": [1, 2.5, {\"a\": null}]}");
  expect_stream_equals_whole(ToolFormat::kHermes, two);
  // A reply cut by max_tokens after a complete body, with no closing tag.
  expect_stream_equals_whole(ToolFormat::kHermes,
                             "<tool_call>{\"name\": \"a\", \"arguments\": {\"x\":1}}");
  // No call at all, with text that looks like the start of a tag.
  expect_stream_equals_whole(ToolFormat::kHermes, "a < b and <tool_cal is not a tag <");
}

TEST(ToolStream, EveryByteSplitOfAHarmonyReplyGivesTheNonStreamingArguments) {
  const std::string call =
      "<|channel|>analysis<|message|>I should look.<|end|><|start|>assistant<|channel|>commentary "
      "to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\", \"n\": [1,2]}";
  ASSERT_EQ(parse_tool_calls(ToolFormat::kHarmony, call + "<|call|>").calls.size(), 1u);
  expect_stream_equals_whole(ToolFormat::kHarmony, call + "<|call|>");
  expect_stream_equals_whole(ToolFormat::kHarmony, call);  // cut before the terminator
  // Arguments that are not JSON come back verbatim on both routes.
  expect_stream_equals_whole(
      ToolFormat::kHarmony,
      "<|channel|>commentary to=functions.f<|message|>{broken <| x<|call|>");
  expect_stream_equals_whole(ToolFormat::kHarmony,
                             "<|channel|>final<|message|>It is sunny.<|return|>");
}

// DeepSeek-V4's DSML calls, split at every byte. The stream reports a
// call when its invoke closes; the non-streaming route is the same parser fed
// the whole text, so content, names and arguments agree byte for byte.
TEST(ToolStream, EveryByteSplitOfADeepseekV4ReplyGivesTheNonStreamingArguments) {
  const std::string open = "\n\n<｜DSML｜tool_calls>\n";
  const std::string close = "</｜DSML｜tool_calls>";
  const std::string inv_a =
      "<｜DSML｜invoke name=\"get_weather\">\n"
      "<｜DSML｜parameter name=\"city\" string=\"true\">Par\"is </｜DSML｜inv é</｜DSML｜parameter>\n"
      "<｜DSML｜parameter name=\"n\" string=\"false\">[1, 2.5, {\"a\": null}]</｜DSML｜parameter>\n"
      "</｜DSML｜invoke>\n";
  const std::string inv_b = "<｜DSML｜invoke name=\"b\">\n\n</｜DSML｜invoke>\n";
  const std::string two = "I will <look>.\n" + open + inv_a + inv_b + close;
  const ToolParseResult whole = parse_tool_calls(ToolFormat::kDeepseekV4, two);
  ASSERT_EQ(whole.calls.size(), 2u);
  EXPECT_EQ(whole.content, "I will <look>.\n");
  EXPECT_EQ(whole.calls[0].arguments,
            "{\"city\": \"Par\\\"is </｜DSML｜inv \xc3\xa9\", \"n\": [1, 2.5, {\"a\": null}]}");
  EXPECT_EQ(whole.calls[1].arguments, "{}");
  expect_stream_equals_whole(ToolFormat::kDeepseekV4, two);
  // Text after the block (dropped) and the EOS the decode kept.
  expect_stream_equals_whole(ToolFormat::kDeepseekV4, open + inv_b + close + "<｜end▁of▁sentence｜> x");
  // Cut inside the block with no call reported: all of it is content.
  expect_stream_equals_whole(ToolFormat::kDeepseekV4, "a" + open + inv_a.substr(0, 60));
  // A good call, then a broken one: the first stays, the rest is dropped.
  expect_stream_equals_whole(ToolFormat::kDeepseekV4, open + inv_b + "<｜DSML｜invoke nme=\"x\">\n");
  // No block; text that looks like the marker's start, and trailing newlines.
  expect_stream_equals_whole(ToolFormat::kDeepseekV4, "a <｜DSML｜tool b\n\n<｜DSML｜too");
  // A string="false" value that is not JSON (quoted on both routes).
  expect_stream_equals_whole(
      ToolFormat::kDeepseekV4,
      open + "<｜DSML｜invoke name=\"f\">\n<｜DSML｜parameter name=\"p\" string=\"false\">a b"
             "</｜DSML｜parameter>\n</｜DSML｜invoke>\n" + close);
}

// The ticket's given decision 4: a malformed call streams as content, nothing
// throws, and no call is left started.
TEST(ToolStream, AMalformedHermesCallStreamsAsContent) {
  for (const std::string& text :
       {std::string("It is <tool_call>{broken</tool_call> sunny."),
        std::string("<tool_call>{\"name\": 7, \"arguments\": {}}</tool_call>"),
        std::string("<tool_call>{\"name\": \"a\"}</tool_call>"),
        std::string("x<tool_call>{\"name\": \"a\", \"argu")}) {  // cut inside the body
    ASSERT_TRUE(parse_tool_calls(ToolFormat::kHermes, text).calls.empty());
    expect_stream_equals_whole(ToolFormat::kHermes, text);  // content == the whole reply
  }
  // A valid call, then a malformed one: the stream cannot take the first back.
  // It stays a call, complete, and the malformed span is content (decision 20).
  const std::string bad = "<tool_call>{\"name\": \"b\", \"arguments\": {</tool_call>";
  const std::string mixed =
      "pre <tool_call>{\"name\": \"a\", \"arguments\": {\"x\": 1}}</tool_call>\n" + bad;
  for (size_t k = 0; k <= mixed.size(); ++k) {
    ToolStream ts(ToolFormat::kHermes, true, nullptr);
    Streamed got;
    accumulate(ts.push(mixed.substr(0, k), false), &got);
    accumulate(ts.push(mixed.substr(k), false), &got);
    accumulate(ts.push("", true), &got);
    ASSERT_EQ(got.calls.size(), 1u) << k;
    EXPECT_EQ(got.calls[0].name, "a");
    EXPECT_EQ(got.calls[0].arguments, "{\"x\": 1}");
    EXPECT_EQ(got.content, "pre " + bad) << k;
  }
}

TEST(ToolStream, ParallelFalseAndTheSpecialTextFilter) {
  const std::string two =
      "<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>"
      "<tool_call>{\"name\": \"b\", \"arguments\": {}}</tool_call>";
  ToolStream one(ToolFormat::kHermes, /*parallel=*/false, nullptr);
  Streamed got;
  accumulate(one.push(two, false), &got);
  accumulate(one.push("", true), &got);
  ASSERT_EQ(got.calls.size(), 1u);  // index 0 only, as vLLM filters
  EXPECT_EQ(got.calls[0].name, "a");

  // Special-token text never reaches streamed content, wherever the split falls.
  auto strip = std::make_shared<std::vector<std::string>>(
      std::vector<std::string>{"<|im_end|>", "<|endoftext|>"});
  const std::string text = "a <| b<|im_end|> c <<|endoftext|>";
  for (size_t k = 0; k <= text.size(); ++k) {
    ToolStream ts(ToolFormat::kHermes, true, strip);
    std::string content = ts.push(text.substr(0, k), false).content;
    EXPECT_EQ(std::string("a <| b c <").compare(0, content.size(), content), 0) << k;
    content += ts.push(text.substr(k), false).content;
    content += ts.push("", true).content;
    EXPECT_EQ(content, "a <| b c <") << k;
  }
  EXPECT_EQ(hermes_content_holdback_bytes(), std::string("<tool_call>").size() - 1);
}

// --- HTTP -------------------------------------------------------------------

namespace {

// The stub engine: every request emits the scripted pieces in order, one token
// per step, then finishes. Token id kBase + i decodes to pieces[i].
constexpr int32_t kBase = 1000;

struct ScriptedForward {
  std::vector<std::string> pieces;
  std::map<uint64_t, int> produced;
  // Per request, in arrival order: how many prompt tokens of its first step
  // are not the pad id 0. The fixture tokenizer pads every prompt to 512
  // tokens, so usage.prompt_tokens cannot show a longer prompt; this can.
  std::vector<int> prompt_nonpad;
  std::mutex mu;

  int32_t operator()(const tnd::BatchAssembler::AssembledBatch& b, const ServerSamplingParams&,
                     const std::vector<std::vector<int32_t>>*, const RowSampling*, uint64_t* rid,
                     int32_t* tok, bool* fin, int32_t*, int32_t*, int32_t*) {
    std::lock_guard<std::mutex> lk(mu);
    const int n = b.num_reqs;
    for (int i = 0; i < n; ++i) {
      rid[i] = b.req_ids[i];
      const int c = produced[b.req_ids[i]]++;
      if (c == 0) {
        int nonpad = 0;
        for (int32_t k = b.query_start_loc[i]; k < b.query_start_loc[i + 1]; ++k)
          nonpad += b.token_ids[k] != 0;
        prompt_nonpad.push_back(nonpad);
      }
      // One token past the script, decoding to "", carries the finish.
      tok[i] = kBase + c;
      fin[i] = c >= static_cast<int>(pieces.size());
    }
    return n;
  }
};

class ToolCallsHttpTest : public ::testing::Test {
 protected:
  void start(const char* template_source, std::vector<std::string> pieces) {
    fwd_.pieces = std::move(pieces);
    tok_ = tnd::tokenize::Tokenizer::from_pretrained(TND_TEST_TOKENIZER_DIR);
    ASSERT_NE(tok_, nullptr);
    tmpl_.reset(new ChatTemplate(template_source, "", ""));
    ServeConfig cfg;
    cfg.num_blocks = 256;
    cfg.block_size = 16;
    cfg.max_num_seqs = 8;
    cfg.max_num_tokens = 4096;
    loop_.reset(new ServeLoop(cfg, std::ref(fwd_), [this](const std::vector<int32_t>& ids) {
      std::string out;
      for (int32_t id : ids) {
        const int i = id - kBase;
        if (i >= 0 && i < static_cast<int>(fwd_.pieces.size())) out += fwd_.pieces[i];
      }
      return out;
    }));
    loop_->start();
    server_.reset(new HttpServer(*loop_, *tmpl_, *tok_, "test-model", "127.0.0.1", 0));
    port_ = server_->prepare_and_bind();
    ASSERT_GT(port_, 0);
    serve_thread_ = std::thread([this] { server_->listen_after_bind(); });
  }

  void TearDown() override {
    if (server_) {
      server_->stop();
      if (serve_thread_.joinable()) serve_thread_.join();
    }
    if (loop_) loop_->stop();
    server_.reset();
    loop_.reset();
  }

  // POST a streamed chat request and return the JSON of each `data:` frame
  // before `[DONE]`. Fails the test when the stream does not end in `[DONE]`.
  std::vector<json> post_stream(const std::string& extra) {
    std::vector<json> chunks;
    auto r = post(extra + ",\"stream\":true");
    EXPECT_TRUE(r != nullptr);
    if (!r) return chunks;
    EXPECT_EQ(r->status, 200) << r->body;
    EXPECT_EQ(r->get_header_value("Content-Type"), "text/event-stream");
    bool done = false;
    size_t pos = 0;
    for (size_t e; (e = r->body.find("\n\n", pos)) != std::string::npos; pos = e + 2) {
      const std::string frame = r->body.substr(pos, e - pos);
      EXPECT_EQ(frame.compare(0, 6, "data: "), 0) << frame;
      EXPECT_FALSE(done) << "a frame after [DONE]";
      if (frame == "data: [DONE]") done = true;
      else chunks.push_back(json::parse(frame.substr(6)));
    }
    EXPECT_TRUE(done) << r->body;
    return chunks;
  }

  // POST a chat request; `extra` is appended to the body's fields.
  httplib::Result post(const std::string& extra) {
    httplib::Client c("127.0.0.1", port_);
    c.set_read_timeout(20, 0);
    return c.Post("/v1/chat/completions",
                  "{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\","
                  "\"content\":\"What is the weather in Paris?\"}]" + extra + "}",
                  "application/json");
  }

  ScriptedForward fwd_;
  std::unique_ptr<tnd::tokenize::Tokenizer> tok_;
  std::unique_ptr<ChatTemplate> tmpl_;
  std::unique_ptr<ServeLoop> loop_;
  std::unique_ptr<HttpServer> server_;
  std::thread serve_thread_;
  int port_ = 0;
};

const std::vector<std::string> kOneCall = {
    "<tool", "_call>\n", "{\"name\": \"get_weather\", ", "\"arguments\": {\"city\": ",
    "\"Paris\"}}", "\n</tool_call>"};

}  // namespace

// The ticket's done-criterion for the non-streaming half.
TEST_F(ToolCallsHttpTest, AHermesCallComesBackInTheOpenAiShape) {
  start(kHermesTemplate, kOneCall);
  auto r = post(tools_field());
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200) << r->body;
  const json j = json::parse(r->body);
  EXPECT_EQ(j["object"], "chat.completion");
  const json& choice = j["choices"][0];
  EXPECT_EQ(choice["finish_reason"], "tool_calls");
  const json& msg = choice["message"];
  EXPECT_EQ(msg["role"], "assistant");
  EXPECT_TRUE(msg["content"].is_null()) << r->body;  // only a call was produced
  ASSERT_TRUE(msg["tool_calls"].is_array());
  ASSERT_EQ(msg["tool_calls"].size(), 1u);
  const json& tc = msg["tool_calls"][0];
  EXPECT_TRUE(std::regex_match(tc["id"].get<std::string>(),
                               std::regex("^chatcmpl-tool-[0-9a-f]{16}$")));
  EXPECT_EQ(tc["type"], "function");
  EXPECT_EQ(tc["function"]["name"], "get_weather");
  ASSERT_TRUE(tc["function"]["arguments"].is_string());
  EXPECT_EQ(tc["function"]["arguments"], "{\"city\": \"Paris\"}");
  EXPECT_GT(j["usage"]["completion_tokens"].get<int>(), 0);

  // The tools were rendered into the prompt: the same request with
  // tool_choice "none" renders none, so its prompt holds fewer real tokens,
  // and its reply is not parsed, so the model's text comes back as content.
  auto none = post(tools_field() + ",\"tool_choice\":\"none\"");
  ASSERT_TRUE(none != nullptr);
  ASSERT_EQ(none->status, 200) << none->body;
  const json n = json::parse(none->body);
  {
    std::lock_guard<std::mutex> lk(fwd_.mu);
    ASSERT_EQ(fwd_.prompt_nonpad.size(), 2u);
    EXPECT_GT(fwd_.prompt_nonpad[0], fwd_.prompt_nonpad[1]);
  }
  EXPECT_EQ(n["choices"][0]["finish_reason"], "stop");
  EXPECT_FALSE(n["choices"][0]["message"].contains("tool_calls"));
  EXPECT_NE(n["choices"][0]["message"]["content"].get<std::string>().find("<tool_call>"),
            std::string::npos);
}

TEST_F(ToolCallsHttpTest, TextThenTwoCallsAndParallelFalse) {
  start(kHermesTemplate,
        {"Checking both.\n", "<tool_call>{\"name\": \"a\", \"arguments\": {\"x\": 1}}</tool_call>",
         "\n<tool_call>{\"name\": \"b\", \"arguments\": {}}", "</tool_call>"});
  auto r = post(tools_field());
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200) << r->body;
  json msg = json::parse(r->body)["choices"][0]["message"];
  EXPECT_EQ(msg["content"], "Checking both.\n");
  ASSERT_EQ(msg["tool_calls"].size(), 2u);
  EXPECT_EQ(msg["tool_calls"][1]["function"]["name"], "b");
  EXPECT_NE(msg["tool_calls"][0]["id"], msg["tool_calls"][1]["id"]);

  r = post(tools_field() + ",\"parallel_tool_calls\":false");
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200) << r->body;
  msg = json::parse(r->body)["choices"][0]["message"];
  ASSERT_EQ(msg["tool_calls"].size(), 1u);
  EXPECT_EQ(msg["tool_calls"][0]["function"]["name"], "a");
}

TEST_F(ToolCallsHttpTest, AReplyWithoutACallAndAMalformedCallAreOrdinaryResponses) {
  start(kHermesTemplate, {"It is ", "sunny. ", "<tool_call>{broken</tool_call>"});
  auto r = post(tools_field());
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200) << r->body;
  const json j = json::parse(r->body);
  EXPECT_EQ(j["choices"][0]["finish_reason"], "stop");
  EXPECT_FALSE(j["choices"][0]["message"].contains("tool_calls"));
  EXPECT_EQ(j["choices"][0]["message"]["content"], "It is sunny. <tool_call>{broken</tool_call>");
  // No tools in the request: untouched, as before this change.
  r = post("");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200);
  EXPECT_EQ(json::parse(r->body)["choices"][0]["finish_reason"], "stop");
}

// The streamed half. The exact chunk sequence for text, then two
// Hermes calls, with the usage chunk.
TEST_F(ToolCallsHttpTest, AStreamOfTextThenTwoHermesCalls) {
  start(kHermesTemplate,
        {"Checking both.\n", "<tool", "_call>{\"name\": \"a\", \"arguments\": {\"x\":1}}</tool_call>",
         "\n<tool_call>{\"name\": \"b\", ", "\"arguments\": {}}", "</tool_call>"});
  const std::vector<json> c =
      post_stream(tools_field() + ",\"stream_options\":{\"include_usage\":true}");
  ASSERT_EQ(c.size(), 6u) << json(c).dump(1);
  for (size_t i = 0; i < c.size(); ++i) {
    EXPECT_EQ(c[i]["object"], "chat.completion.chunk");
    EXPECT_EQ(c[i]["id"], c[0]["id"]);
    EXPECT_EQ(c[i]["model"], "test-model");
    if (i < 5) {
      ASSERT_EQ(c[i]["choices"].size(), 1u);
      EXPECT_EQ(c[i]["choices"][0]["index"], 0);
    }
    if (i < 4) EXPECT_TRUE(c[i]["choices"][0]["finish_reason"].is_null()) << i;
  }
  // 1. The role, before any token (vLLM's first chunk).
  EXPECT_EQ(c[0]["choices"][0]["delta"], json({{"role", "assistant"}, {"content", ""}}));
  // 2. The text before the first call. "<tool" is held: it may be a tag.
  EXPECT_EQ(c[1]["choices"][0]["delta"], json({{"content", "Checking both.\n"}}));
  // 3. Call 0: id, type and name in one entry, the arguments in the next.
  const json& d2 = c[2]["choices"][0]["delta"];
  EXPECT_TRUE(d2["content"].is_null()) << d2.dump();
  ASSERT_EQ(d2["tool_calls"].size(), 2u) << d2.dump();
  const std::string id0 = d2["tool_calls"][0]["id"].get<std::string>();
  EXPECT_TRUE(std::regex_match(id0, std::regex("^chatcmpl-tool-[0-9a-f]{16}$")));
  EXPECT_EQ(d2["tool_calls"][0],
            json({{"id", id0}, {"type", "function"}, {"index", 0}, {"function", {{"name", "a"}}}}));
  // The model wrote {"x":1}; the stream sends what the non-streaming route returns.
  EXPECT_EQ(d2["tool_calls"][1],
            json({{"index", 0}, {"function", {{"arguments", "{\"x\": 1}"}}}}));
  // 4. Call 1, sent when its closing tag arrived. The "\n" between the calls is not content.
  const json& d3 = c[3]["choices"][0]["delta"];
  ASSERT_EQ(d3["tool_calls"].size(), 2u) << d3.dump();
  const std::string id1 = d3["tool_calls"][0]["id"].get<std::string>();
  EXPECT_NE(id1, id0);
  EXPECT_EQ(d3["tool_calls"][0],
            json({{"id", id1}, {"type", "function"}, {"index", 1}, {"function", {{"name", "b"}}}}));
  EXPECT_EQ(d3["tool_calls"][1], json({{"index", 1}, {"function", {{"arguments", "{}"}}}}));
  // 5. The end: an empty delta and the tool_calls reason.
  EXPECT_EQ(c[4]["choices"][0]["delta"], json::object());
  EXPECT_EQ(c[4]["choices"][0]["finish_reason"], "tool_calls");
  // 6. The usage chunk: no choices, the driver's token count.
  EXPECT_TRUE(c[5]["choices"].empty());
  EXPECT_GT(c[5]["usage"]["completion_tokens"].get<int>(), 0);
  EXPECT_EQ(c[5]["usage"]["total_tokens"].get<int>(),
            c[5]["usage"]["prompt_tokens"].get<int>() +
                c[5]["usage"]["completion_tokens"].get<int>());

  // The same reply, not streamed: the same content, names and arguments.
  auto r = post(tools_field());
  ASSERT_TRUE(r != nullptr);
  const json msg = json::parse(r->body)["choices"][0]["message"];
  EXPECT_EQ(msg["content"], c[1]["choices"][0]["delta"]["content"]);
  EXPECT_EQ(msg["tool_calls"][0]["function"]["arguments"],
            d2["tool_calls"][1]["function"]["arguments"]);
  EXPECT_EQ(msg["tool_calls"][1]["function"]["name"], "b");

  // parallel_tool_calls false: call 0 only, and no usage chunk when not asked.
  const std::vector<json> one = post_stream(tools_field() + ",\"parallel_tool_calls\":false");
  ASSERT_EQ(one.size(), 4u) << json(one).dump(1);
  EXPECT_EQ(one[2]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "a");
  EXPECT_EQ(one[3]["choices"][0]["finish_reason"], "tool_calls");
}

TEST_F(ToolCallsHttpTest, AStreamWithAMalformedCallIsContentAndStops) {
  start(kHermesTemplate, {"It is ", "sunny. ", "<tool_call>{bro", "ken</tool_call>", " ok <"});
  const std::vector<json> c = post_stream(tools_field());
  std::string content;
  for (size_t i = 1; i < c.size(); ++i) {
    const json& d = c[i]["choices"][0]["delta"];
    EXPECT_FALSE(d.contains("tool_calls")) << d.dump();
    if (d.contains("content")) content += d["content"].get<std::string>();
    // No chunk shows a piece of the tag before the call is decided.
    if (i == 3) EXPECT_EQ(d["content"], "<tool_call>{broken</tool_call>");
  }
  // The trailing "<" was held as a possible tag and came out in the last chunk.
  EXPECT_EQ(c.back()["choices"][0]["delta"], json({{"content", "<"}}));
  EXPECT_EQ(c.back()["choices"][0]["finish_reason"], "stop");
  EXPECT_EQ(content, "It is sunny. <tool_call>{broken</tool_call> ok <");
  // The non-streaming route returns the same content for the same reply.
  auto r = post(tools_field());
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(json::parse(r->body)["choices"][0]["message"]["content"], content);
}

TEST_F(ToolCallsHttpTest, AStreamCutByMaxTokensKeepsLengthAndAStreamWithoutToolsIsUnchanged) {
  // The body is complete but the closing tag never comes: the call is sent in
  // the last chunk, and the reason stays "length" (vLLM resolve_finish_reason).
  start(kHermesTemplate, {"<tool_call>", "{\"name\": \"a\", \"arguments\": {}}", "\n", "x", "y"});
  httplib::Client cl("127.0.0.1", port_);
  cl.set_read_timeout(20, 0);
  auto r = cl.Post("/v1/chat/completions",
                   "{\"model\":\"m\",\"max_tokens\":3,\"stream\":true,\"messages\":[{\"role\":"
                   "\"user\",\"content\":\"hi\"}]" + tools_field() + "}",
                   "application/json");
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200) << r->body;
  const size_t last = r->body.rfind("data: {");
  ASSERT_NE(last, std::string::npos);
  const json fin = json::parse(r->body.substr(last + 6, r->body.find("\n\n", last) - last - 6));
  EXPECT_EQ(fin["choices"][0]["finish_reason"], "length") << r->body;
  ASSERT_EQ(fin["choices"][0]["delta"]["tool_calls"].size(), 2u) << r->body;
  EXPECT_EQ(fin["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "a");
  EXPECT_EQ(fin["choices"][0]["delta"]["tool_calls"][1]["function"]["arguments"], "{}");

  // No tools: no role chunk, raw text, as before streamed tool calls.
  const std::vector<json> plain = post_stream("");
  ASSERT_FALSE(plain.empty());
  EXPECT_EQ(plain[0]["choices"][0]["delta"], json({{"content", "<tool_call>"}}));
  EXPECT_EQ(plain.back()["choices"][0]["delta"], json::object());
  // tool_choice "none": tools are not active, so the same old stream.
  const std::vector<json> none = post_stream(tools_field() + ",\"tool_choice\":\"none\"");
  ASSERT_FALSE(none.empty());
  EXPECT_EQ(none[0]["choices"][0]["delta"], json({{"content", "<tool_call>"}}));
}

TEST_F(ToolCallsHttpTest, WhatTheServerCannotServeIs400) {
  // This server has no grammar compiler, so a forced tool choice (the first
  // three rows) is refused by the grammar path; with a compiler it
  // is served, see tests/test_server_tool_choice.cpp.
  start(kHermesTemplate, kOneCall);
  for (const std::string& extra : {
           tools_field() + ",\"tool_choice\":\"required\"",
           tools_field() + ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":"
                           "\"get_weather\"}}",
           tools_field() + ",\"stream\":true,\"tool_choice\":\"required\"",
           std::string(",\"tools\":\"get_weather\""),          // malformed shape
           std::string(",\"tool_choice\":\"required\""),       // no tools
       }) {
    auto r = post(extra);
    ASSERT_TRUE(r != nullptr) << extra;
    EXPECT_EQ(r->status, 400) << extra << " -> " << r->body;
    const json j = json::parse(r->body);
    EXPECT_EQ(j["error"]["type"], "invalid_request_error");
    EXPECT_FALSE(j["error"]["message"].get<std::string>().empty());
  }
}

TEST_F(ToolCallsHttpTest, AModelWithNoKnownToolFormatAnswers400ToARequestWithTools) {
  start(kPlainTemplate, {"plain ", "answer"});
  auto r = post(tools_field());
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 400) << r->body;
  EXPECT_NE(json::parse(r->body)["error"]["message"].get<std::string>().find("tool-call format"),
            std::string::npos);
  // The same model still serves a request without tools, and one that sends
  // tools with tool_choice "none".
  r = post("");
  ASSERT_TRUE(r != nullptr);
  ASSERT_EQ(r->status, 200) << r->body;
  EXPECT_EQ(json::parse(r->body)["choices"][0]["message"]["content"], "plain answer");
  r = post(tools_field() + ",\"tool_choice\":\"none\"");
  ASSERT_TRUE(r != nullptr);
  EXPECT_EQ(r->status, 200) << r->body;
}
