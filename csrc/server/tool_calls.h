// Tool calls for the C++ OpenAI server.
//
// A tool format is the text convention a model writes a tool call in. Two are
// known here:
//   Hermes   <tool_call>{"name": "f", "arguments": {...}}</tool_call>
//            (Qwen3, Hermes-2-Pro). Rule verified against vLLM's
//            vllm/tool_parsers/hermes_tool_parser.py (main, 2026-11-25).
//   Harmony  a message on the `commentary` channel whose recipient is
//            `functions.NAME`; its content is the arguments (gpt-oss).
//   DeepSeek-V4  a DSML block:
//            \n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="f">\n
//            <｜DSML｜parameter name="k" string="true">v</｜DSML｜parameter>\n
//            </｜DSML｜invoke>\n</｜DSML｜tool_calls>
//            The grammar is the parse half of DeepSeek's reference encoder
//            (docs/models/reference/deepseek-v4-flash/encoding_dsv4.py); the
//            parser is in dsv4_chat.cpp.
//
// Everything here runs on an HTTP worker thread, once per request that carries
// tools. Nothing here runs on the serve driver thread.

#ifndef TND_SERVER_TOOL_CALLS_H_
#define TND_SERVER_TOOL_CALLS_H_

#include <memory>
#include <string>
#include <vector>

#include "csrc/server/openai_schema.h"

namespace tnd {
namespace server {

enum class ToolFormat { kNone, kHermes, kHarmony, kDeepseekV4 };

const char* tool_format_name(ToolFormat f);

// The tool format of the loaded model, from what the checkpoint declares and
// never from its name. kHarmony when the tokenizer is a Harmony tokenizer
// (Tokenizer::is_harmony()). kHermes when the chat template's source contains
// both Hermes tags and the JSON keys "name" and "arguments", and neither
// `<function=` (Qwen3-Coder's XML body) nor `<arg_key>` (GLM's body): the
// template itself tells the model to write Hermes JSON. kNone otherwise.
ToolFormat detect_tool_format(bool harmony_tokenizer, const std::string& template_source);

// The same, for a server whose chat renderer is known: `deepseek_v4_chat` is
// true when the renderer is ChatTemplate::Format::kDeepseekV4 (chosen from
// the tokenizer's added tokens, select_chat_format). Then the answer is
// kDeepseekV4: the V4 renderer writes the DSML tool prompt, so the model
// answers in DSML. Otherwise it is the two-argument form.
ToolFormat detect_tool_format(bool harmony_tokenizer, const std::string& template_source,
                              bool deepseek_v4_chat);

// The opening Hermes tag. The HTTP server asks the tokenizer whether this text
// is a special token.
extern const char kHermesToolCallOpen[];
extern const char kHermesToolCallClose[];

// Throws std::invalid_argument (HTTP 400 through the chat handler's phase-1
// catch) for a tool request this server cannot serve:
//   - tools are active and `format` is kNone;
//   - tool_choice is "required" or a named function and `format` is kHarmony:
//     the forced reply is bare JSON under a grammar (below), and a Harmony
//     reply must be channel markup;
//   - tool_choice is "required" or a named function and `format` is
//     kDeepseekV4: no test or run has served that pair.
// A request with no active tools never throws. A streamed request with tools
// is served. A forced choice on a Hermes model is served through a
// grammar; the grammar path's own refusals answer 400 later.
void check_tool_request(const ChatCompletionRequest& r, ToolFormat format);

// Throws std::invalid_argument (the chat handler answers 400) for a client's
// structured-output constraint (`response_format`, `structured_outputs`) this
// server cannot place in the reply:
//   - `format` is kHarmony: the grammar constrains the reply from its first
//     token, and a Harmony reply opens with channel markup, so the JSON would
//     land outside `content`;
//   - `format` is kDeepseekV4 and the request is in thinking mode
//     (dsv4_options_from_request): the reply opens with reasoning up to
//     `</think>`, so the JSON would land in `reasoning_content`.
// A request with no constraint never throws. The forced tool choice's own
// grammar is refused for both formats by check_tool_request.
void check_structured_output_request(const ChatCompletionRequest& r, ToolFormat format);

// --- Forced tool choice -------------------------------------------
// `tool_choice` "required" and a named function are served by constraining the
// reply to a JSON schema built from `tools`, as vLLM's JSON path does
// (vllm/tool_parsers/utils.py get_json_schema_from_tools, read 2026-11-26):
//   named     the function's `parameters`; {"type":"object","properties":{}}
//             when it has none
//   required  {"type":"array","minItems":1,"items":{"type":"object","anyOf":
//             [{"properties":{"name":{"type":"string","enum":[NAME]},
//               "parameters":P},"required":["name","parameters"]}, ...]}};
//             "maxItems":1 only when parallel_tool_calls is false; the tools'
//             `$defs` are moved to the top level.
// The reply is that JSON, not the model's own tool markup.

inline bool tool_choice_forced(const ChatCompletionRequest& r) {
  return r.tool_choice == ToolChoice::kRequired || r.tool_choice == ToolChoice::kNamed;
}

// The schema for r (tool_choice_forced(r) must hold). Throws
// std::invalid_argument (HTTP 400) when a tool's `$defs` is not an object or
// when two tools give one definition name two different schemas.
nlohmann::ordered_json forced_tool_schema(const ChatCompletionRequest& r);

// The schema as the GrammarSpec the grammar compiler takes. It replaces a
// client's response_format / structured_outputs, as in vLLM
// (vllm/tool_parsers/abstract_tool_parser.py adjust_request).
GrammarSpec forced_tool_grammar(const ChatCompletionRequest& r);

// One tool call read from a reply. `arguments` is JSON text.
struct ParsedToolCall {
  std::string name;
  std::string arguments;
};

struct ToolParseResult {
  // The reply's text outside tool calls. Hermes: the text before the first
  // call, or the whole reply when no call parsed. Harmony: the `final` channel.
  std::string content;
  std::vector<ParsedToolCall> calls;
};

// Non-streaming: read the whole reply. Never throws on model text. Hermes
// follows vLLM's all-or-nothing rule: one malformed call returns the whole
// reply as content and no calls. kDeepseekV4 is the streaming parser fed the
// whole reply once with `final` (its rule is at make_dsv4_tool_call_parser),
// so its two routes agree by construction. kNone returns the text as content.
ToolParseResult parse_tool_calls(ToolFormat format, const std::string& text);

// What a parser reports while the reply grows. ToolStream (below) turns these
// into `delta.content` and `delta.tool_calls`.
struct ToolParseEvent {
  enum Kind {
    kText,       // text: a content fragment
    kCallStart,  // index, text: the function name
    kCallArgs,   // index, text: a fragment of the arguments text
    kCallEnd,    // index
  };
  Kind kind = kText;
  int index = -1;  // the call's position in the reply, from 0; -1 for kText
  std::string text;
};

// A parser over the growing text of one reply. One instance per request.
class ToolCallParser {
 public:
  virtual ~ToolCallParser() = default;
  // `text_so_far` is the whole reply decoded so far, from its first byte; each
  // call passes the previous text plus what arrived since. Returns the events
  // that are new. `final` says no more text will come: held-back text is
  // released and an open call is closed. Events are never taken back.
  //
  // What the events add up to, against parse_tool_calls on the same text:
  //   Hermes   A call is reported only when its body is complete (its closing
  //            tag arrived, or `final`) and valid by the non-streaming rule:
  //            kCallStart, one kCallArgs with the whole arguments text, kCallEnd.
  //            So a call's fragments are byte-equal to the non-streaming
  //            `arguments`. An invalid body comes back whole, tags included, as
  //            kText. Text after a reported call is dropped, as the
  //            non-streaming route drops it. The two routes agree exactly when
  //            every call is valid and when none is; a reply that mixes valid
  //            and malformed calls keeps its valid calls here and is all
  //            content there.
  //   Harmony  A call starts when its `<|message|>` marker arrived; its content
  //            is reported as it grows. Always equal to parse_tool_calls.
  virtual std::vector<ToolParseEvent> feed(const std::string& text_so_far, bool final) = 0;
};

// nullptr for kNone.
std::unique_ptr<ToolCallParser> make_tool_call_parser(ToolFormat format);

// vLLM's id for one tool call: "chatcmpl-tool-" and 16 lower-case hex digits
// of 64 random bits (vllm/renderers/chat_utils/tool_call.py make_tool_call_id,
// vllm/utils/__init__.py random_uuid). The 16 is vLLM's wire format, not a
// tuning value. The id only pairs a call with its later tool message; it
// guards nothing.
std::string make_tool_call_id();

// The `tool_calls` array of a chat response: [{id, type: "function",
// function: {name, arguments}}]. `parallel` false keeps the first call only
// (vLLM maybe_filter_parallel_tool_calls).
nlohmann::ordered_json tool_calls_json(const std::vector<ParsedToolCall>& calls, bool parallel);

// Content hold-back of the Hermes stream, in bytes: a suffix of the reply that
// is a proper prefix of `<tool_call>` is not sent until it is decided. Derived
// from the tag: strlen("<tool_call>") - 1. Not a tuning value.
size_t hermes_content_holdback_bytes();

// Removes special-token texts from text that arrives in fragments. A suffix
// that could be the start of one of the texts is held until the next fragment
// decides it, so the bound on held bytes is the longest text's length minus 1.
// The whole-text counterpart is strip_special_texts.
class StreamTextFilter {
 public:
  // `strip` may be null or empty: push then returns its input.
  explicit StreamTextFilter(std::shared_ptr<const std::vector<std::string>> strip);
  // Returns the text that is safe to send. `final` releases what is held.
  std::string push(const std::string& fragment, bool final);

 private:
  std::shared_ptr<const std::vector<std::string>> strip_;
  std::string held_;
};

// What one SSE chunk's `delta` carries for a streamed tool request.
struct ToolStreamDelta {
  std::string content;
  // null, or a non-empty array in vLLM's chunk shape
  // (vllm/tool_parsers/hermes_tool_parser.py extract_tool_calls_streaming):
  //   a call's first entry  {"id", "type": "function", "index", "function": {"name"}}
  //   an arguments entry    {"index", "function": {"arguments": fragment}}
  // The first entry has no `arguments` key and an arguments entry has no id,
  // as vLLM dumps them (exclude_unset).
  nlohmann::json tool_calls;
  bool empty() const { return content.empty() && tool_calls.is_null(); }
};

// One streamed chat request with active tools: the reply text so far, its
// parser, and what was sent. Lives on the HTTP worker that writes the stream;
// the serve driver thread never touches it.
class ToolStream {
 public:
  // `parallel` false sends the entries of call 0 only (vLLM
  // maybe_filter_parallel_tool_calls). `strip` is the special-token texts to
  // remove from content; null when the request decodes without them.
  ToolStream(ToolFormat format, bool parallel,
             std::shared_ptr<const std::vector<std::string>> strip);
  // Appends `new_text` to the reply and returns what became sendable.
  // `final`: the engine finished; held text is released, an open call ends.
  ToolStreamDelta push(const std::string& new_text, bool final);
  // True once a call's first entry was sent: with the engine's reason `stop`
  // the stream's finish_reason is then "tool_calls".
  bool calls_sent() const { return calls_sent_ > 0; }
  // The whole reply so far (the Harmony stream reads its reasoning from it).
  const std::string& text() const { return text_; }

 private:
  std::unique_ptr<ToolCallParser> parser_;
  StreamTextFilter filter_;
  std::string text_;
  bool parallel_;
  int calls_sent_ = 0;
};

// Non-streaming: the calls of a forced reply (vLLM
// vllm/parser/abstract_parser.py _extract_tool_calls). `content` is always "".
//   named     empty or whitespace-only text: no call. Otherwise one call,
//             `name`, whose arguments are the text as written.
//   required  the text must be a JSON array whose every element is an object
//             with a string "name" and a "parameters" that is an object, null
//             or absent; otherwise no call. Each call's arguments are its
//             parameters printed with Python's separators.
// Never throws on model text.
ToolParseResult parse_forced_tool_calls(ToolChoice choice, const std::string& name,
                                        const std::string& text);

// One streamed chat request with a forced tool choice. Lives on the HTTP
// worker that writes the stream.
//   named     every non-empty text fragment is one entry at index 0. The first
//             is {"id","type":"function","index":0,"function":{"name",
//             "arguments": fragment}}; later ones {"index":0,"function":
//             {"arguments": fragment}} (vLLM extract_named_tool_call_streaming).
//   required  an element of the reply's array is sent when it closes, as one
//             entry {"id","type":"function","index":i,"function":{"name",
//             "arguments"}} with the same arguments text the non-streaming
//             route returns. vLLM sends the raw text as it grows; that text is
//             not always its own non-streaming string (plan decision 5).
// What is kept: the reply text of this one request, bounded by its max_tokens.
class ForcedToolStream {
 public:
  // `parallel` false sends index 0 only (vLLM maybe_filter_parallel_tool_calls).
  ForcedToolStream(ToolChoice choice, std::string name, bool parallel);
  // `content` of the result is always empty.
  ToolStreamDelta push(const std::string& new_text, bool final);
  bool calls_sent() const { return calls_sent_ > 0; }

 private:
  ToolChoice choice_;
  std::string name_;
  bool parallel_;
  int calls_sent_ = 0;
  // required: the scanner's state over text_.
  std::string text_;
  size_t pos_ = 0;         // the next byte to scan
  int depth_ = 0;          // bracket depth outside strings
  bool in_string_ = false;
  bool escaped_ = false;
  bool done_ = false;      // the top-level array closed, or the text is not one
  size_t elem_start_ = 0;  // where the open depth-1 element began
  int index_ = 0;          // the next element's index
};

// JSON text with Python's default separators (", " and ": ") and UTF-8 left
// as it is: json.dumps(value, ensure_ascii=False). Key order is the value's
// own (ordered_json keeps the order it was parsed in). Invalid UTF-8 in a
// string is replaced with U+FFFD instead of throwing.
std::string python_json_dumps(const nlohmann::ordered_json& value);

// Removes every occurrence of each text in `specials` from `s`, except texts
// listed in `keep`. Used when a tool request had to decode with special tokens
// kept because the tool tags are special tokens themselves.
void strip_special_texts(std::string& s, const std::vector<std::string>& specials,
                         const std::vector<std::string>& keep);

}  // namespace server
}  // namespace tnd

#endif  // TND_SERVER_TOOL_CALLS_H_
