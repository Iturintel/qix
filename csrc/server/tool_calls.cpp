#include "csrc/server/tool_calls.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <utility>

#include "csrc/server/dsv4_chat.h"
#include "csrc/server/harmony_stream.h"

namespace tnd {
namespace server {

using ojson = nlohmann::ordered_json;
using json = nlohmann::json;

const char kHermesToolCallOpen[] = "<tool_call>";
const char kHermesToolCallClose[] = "</tool_call>";

namespace {

const std::string kOpen = kHermesToolCallOpen;
const std::string kClose = kHermesToolCallClose;
// Harmony: a function call's recipient is `functions.NAME` (vLLM
// harmony_utils.py is_function_recipient / extract_function_from_recipient).
const std::string kHarmonyFunctions = "functions.";
constexpr size_t npos = std::string::npos;

// JSON text with Python's default separators (", " and ": ") and UTF-8 left
// as it is: what vLLM's Hermes parser returns as `arguments`
// (json.dumps(arguments, ensure_ascii=False)). Key order is the model's.
void py_dump(const ojson& j, std::string& out) {
  if (j.is_object()) {
    out += '{';
    bool first = true;
    for (auto it = j.begin(); it != j.end(); ++it) {
      if (!first) out += ", ";
      first = false;
      out += ojson(it.key()).dump();
      out += ": ";
      py_dump(it.value(), out);
    }
    out += '}';
  } else if (j.is_array()) {
    out += '[';
    bool first = true;
    for (const auto& e : j) {
      if (!first) out += ", ";
      first = false;
      py_dump(e, out);
    }
    out += ']';
  } else {
    out += j.dump(-1, ' ', false, ojson::error_handler_t::replace);
  }
}

// The length of the longest suffix of text[from..) that is a proper prefix of
// `tag`: bytes that may be the start of a tag still arriving.
size_t partial_overlap(const std::string& text, size_t from, const std::string& tag) {
  const size_t avail = text.size() - from;
  for (size_t k = std::min(tag.size() - 1, avail); k > 0; --k)
    if (text.compare(text.size() - k, k, tag, 0, k) == 0) return k;
  return 0;
}

// One Hermes call body: JSON `{"name": STRING, "arguments": ANY}`. False when
// the body is not that. Both routes use this one rule, so a call the stream
// reports is a call the non-streaming route returns, with the same bytes.
bool read_hermes_body(const std::string& body, ParsedToolCall* out) {
  const ojson j = ojson::parse(body, nullptr, /*allow_exceptions=*/false);
  if (!j.is_object() || !j.contains("name") || !j["name"].is_string() || !j.contains("arguments"))
    return false;
  out->name = j["name"].get<std::string>();
  out->arguments.clear();
  py_dump(j["arguments"], out->arguments);
  return true;
}

ToolParseEvent event(ToolParseEvent::Kind kind, int index, std::string text) {
  ToolParseEvent e;
  e.kind = kind;
  e.index = index;
  e.text = std::move(text);
  return e;
}

class HermesToolCallParser final : public ToolCallParser {
 public:
  std::vector<ToolParseEvent> feed(const std::string& t, bool final) override {
    std::vector<ToolParseEvent> ev;
    for (;;) {
      if (!in_call_) {
        const size_t p = t.find(kOpen, pos_);
        if (p == npos) {
          // Hold back a tail that may be the start of the opening tag.
          const size_t hold = final ? 0 : partial_overlap(t, pos_, kOpen);
          text(ev, t, pos_, t.size() - hold);
          pos_ = t.size() - hold;
          break;
        }
        text(ev, t, pos_, p);
        pos_ = p;
        in_call_ = true;
        close_scan_ = p + kOpen.size();
      }
      // The body is held until its closing tag, or the end of the reply: only
      // then can it be validated, and an event is never taken back.
      const size_t body_start = pos_ + kOpen.size();
      const size_t e = t.find(kClose, close_scan_);
      if (e == npos && !final) {
        // The next search starts where a closing tag could still begin.
        close_scan_ = std::max(body_start, t.size() - std::min(t.size(), kClose.size() - 1));
        break;
      }
      // An unterminated last call runs to the end of the text, as in parse_hermes.
      const size_t body_end = e == npos ? t.size() : e;
      const size_t call_end = e == npos ? t.size() : e + kClose.size();
      ParsedToolCall c;
      if (read_hermes_body(t.substr(body_start, body_end - body_start), &c)) {
        ev.push_back(event(ToolParseEvent::kCallStart, index_, std::move(c.name)));
        ev.push_back(event(ToolParseEvent::kCallArgs, index_, std::move(c.arguments)));
        ev.push_back(event(ToolParseEvent::kCallEnd, index_, ""));
        ++index_;
      } else {
        // Not a call: the span goes out as content, tags included, so nothing
        // the model wrote is lost.
        ev.push_back(event(ToolParseEvent::kText, -1, t.substr(pos_, call_end - pos_)));
      }
      in_call_ = false;
      pos_ = call_end;
      if (e == npos) break;
    }
    return ev;
  }

 private:
  // Text outside a call. Before the first reported call it is content; after
  // one it is dropped, as parse_hermes keeps only the text before the first call.
  void text(std::vector<ToolParseEvent>& ev, const std::string& t, size_t from, size_t to) const {
    if (to > from && index_ == 0)
      ev.push_back(event(ToolParseEvent::kText, -1, t.substr(from, to - from)));
  }

  size_t pos_ = 0;         // text before this offset is decided
  bool in_call_ = false;   // t[pos_] starts an open tag whose body is still held
  size_t close_scan_ = 0;  // no closing tag starts before this offset
  int index_ = 0;          // calls reported so far
};

bool harmony_function_call(const HarmonyMessage& m) {
  return m.channel == "commentary" && m.recipient.size() > kHarmonyFunctions.size() &&
         m.recipient.compare(0, kHarmonyFunctions.size(), kHarmonyFunctions) == 0;
}

// A message still growing may end in the first bytes of its terminator
// (`<|c` of `<|call|>`). They are not arguments. Same rule as harmony_view.
std::string harmony_body(const HarmonyMessage& m, bool final) {
  std::string body = m.content;
  if (m.stop.empty() && !final) {
    const size_t lt = body.rfind("<|");
    if (lt != npos && body.find("|>", lt) == npos) body.resize(lt);
    else if (!body.empty() && body.back() == '<') body.pop_back();
  }
  return body;
}

class HarmonyToolCallParser final : public ToolCallParser {
 public:
  std::vector<ToolParseEvent> feed(const std::string& t, bool final) override {
    std::vector<ToolParseEvent> ev;
    const HarmonyView v = harmony_view(t);
    if (v.content.size() > sent_content_) {
      ev.push_back(event(ToolParseEvent::kText, -1, v.content.substr(sent_content_)));
      sent_content_ = v.content.size();
    }
    size_t k = 0;
    for (const HarmonyMessage& m : HarmonyStreamSplitter().split(t)) {
      if (!harmony_function_call(m)) continue;
      if (k == args_sent_.size()) {
        ev.push_back(event(ToolParseEvent::kCallStart, static_cast<int>(k),
                           m.recipient.substr(kHarmonyFunctions.size())));
        args_sent_.push_back(0);
      }
      const std::string body = harmony_body(m, final);
      if (body.size() > args_sent_[k]) {
        ev.push_back(
            event(ToolParseEvent::kCallArgs, static_cast<int>(k), body.substr(args_sent_[k])));
        args_sent_[k] = body.size();
      }
      if ((!m.stop.empty() || final) && k == ended_) {
        ev.push_back(event(ToolParseEvent::kCallEnd, static_cast<int>(k), ""));
        ++ended_;
      }
      ++k;
    }
    return ev;
  }

 private:
  size_t sent_content_ = 0;
  std::vector<size_t> args_sent_;  // one entry per call started
  size_t ended_ = 0;
};

ToolParseResult parse_hermes(const std::string& text) {
  ToolParseResult r;
  const size_t first = text.find(kOpen);
  if (first == npos) {
    r.content = text;
    return r;
  }
  size_t pos = first;
  for (;;) {
    const size_t p = text.find(kOpen, pos);
    if (p == npos) break;
    const size_t body_start = p + kOpen.size();
    // An unterminated last call runs to the end of the text (vLLM's second
    // regex alternative): a reply cut by max_tokens can still hold valid JSON.
    const size_t e = text.find(kClose, body_start);
    const std::string body =
        e == npos ? text.substr(body_start) : text.substr(body_start, e - body_start);
    ParsedToolCall c;
    if (!read_hermes_body(body, &c)) {
      // All or nothing, as vLLM: a client must not run half of a reply.
      r.calls.clear();
      r.content = text;
      return r;
    }
    r.calls.push_back(std::move(c));
    if (e == npos) break;
    pos = e + kClose.size();
  }
  r.content = text.substr(0, first);
  return r;
}

ToolParseResult parse_harmony(const std::string& text) {
  ToolParseResult r;
  r.content = harmony_view(text).content;
  for (const HarmonyMessage& m : HarmonyStreamSplitter().split(text)) {
    if (!harmony_function_call(m)) continue;
    ParsedToolCall c;
    c.name = m.recipient.substr(kHarmonyFunctions.size());
    c.arguments = harmony_body(m, /*final=*/true);
    r.calls.push_back(std::move(c));
  }
  return r;
}

}  // namespace

const char* tool_format_name(ToolFormat f) {
  switch (f) {
    case ToolFormat::kHermes: return "hermes";
    case ToolFormat::kHarmony: return "harmony";
    case ToolFormat::kDeepseekV4: return "deepseek_v4";
    case ToolFormat::kNone: break;
  }
  return "none";
}

namespace {

// True when `src` names `key` as a quoted JSON key: "key", 'key' or \"key\"
// (a template kept inside a double-quoted Jinja string escapes its quotes).
bool names_json_key(const std::string& src, const std::string& key) {
  return src.find("\"" + key + "\"") != npos || src.find("'" + key + "'") != npos ||
         src.find("\"" + key + "\\\"") != npos;
}

}  // namespace

ToolFormat detect_tool_format(bool harmony_tokenizer, const std::string& template_source) {
  if (harmony_tokenizer) return ToolFormat::kHarmony;
  const std::string& s = template_source;
  if (s.find(kOpen) == npos || s.find(kClose) == npos) return ToolFormat::kNone;
  // The tags alone do not make a template Hermes. Qwen3-Coder puts
  // `<function=NAME><parameter=K>V</parameter></function>` between them and
  // GLM-4.6 puts `NAME<arg_key>K</arg_key><arg_value>V</arg_value>`. The Hermes
  // parser reads a JSON object, so those bodies would come back as content
  // with no call. Such a model gets kNone, and its tools request the 400.
  if (s.find("<function=") != npos || s.find("<arg_key>") != npos) return ToolFormat::kNone;
  // A Hermes template shows the model the JSON body: the keys "name" and
  // "arguments". UNMEASURED: this text rule is checked against the Qwen3,
  // Qwen3-Coder and GLM-4.6 template sources, not against a served checkpoint.
  if (!names_json_key(s, "name") || !names_json_key(s, "arguments")) return ToolFormat::kNone;
  return ToolFormat::kHermes;
}

ToolFormat detect_tool_format(bool harmony_tokenizer, const std::string& template_source,
                              bool deepseek_v4_chat) {
  if (deepseek_v4_chat) return ToolFormat::kDeepseekV4;
  return detect_tool_format(harmony_tokenizer, template_source);
}

void check_tool_request(const ChatCompletionRequest& r, ToolFormat format) {
  if (!r.tools_active()) return;
  if (format == ToolFormat::kNone)
    throw std::invalid_argument(
        "this model declares no tool-call format this server can parse: its chat template does not "
        "tell the model to write <tool_call>{\"name\", \"arguments\"}</tool_call> JSON, and its "
        "tokenizer is not a Harmony tokenizer. A request with `tools` "
        "cannot be served; omit `tools` or send `tool_choice`: \"none\".");
  if (tool_choice_forced(r) && format == ToolFormat::kHarmony)
    throw std::invalid_argument(
        "`tool_choice` \"required\" and a named function are not served for a Harmony model: this "
        "server forces a tool call with a JSON grammar, and a Harmony reply must be channel markup. "
        "Send `tool_choice`: \"auto\" or \"none\".");
  // DeepSeek-V4 refused a forced choice before the grammar route existed,
  // and no test or run has served the pair since. It stays refused until one does: the grammar
  // would start at token 0, ahead of the `</think>` block a thinking reply opens with.
  if (tool_choice_forced(r) && format == ToolFormat::kDeepseekV4)
    throw std::invalid_argument(
        "`tool_choice` \"required\" and a named function are not served for a DeepSeek-V4 model "
        "yet: the forced-choice grammar is untested with this model's reply format. "
        "Send `tool_choice`: \"auto\" or \"none\".");
}

void check_structured_output_request(const ChatCompletionRequest& r, ToolFormat format) {
  if (!r.grammar.active()) return;
  if (format == ToolFormat::kHarmony)
    throw std::invalid_argument(
        "`response_format` and `structured_outputs` are not served for a Harmony model on this "
        "server: the grammar constrains the reply from its first token, and a Harmony reply "
        "opens with channel markup, so the JSON would not land in `content`. Omit them.");
  if (format == ToolFormat::kDeepseekV4 && dsv4_options_from_request(r).thinking)
    throw std::invalid_argument(
        "`response_format` and `structured_outputs` are not served for a DeepSeek-V4 request in "
        "thinking mode on this server: the grammar constrains the reply from its first token, "
        "and a thinking reply opens with its reasoning, so the JSON would not land in "
        "`content`. Send `chat_template_kwargs`: {\"thinking\": false} (or `reasoning_effort`: "
        "\"none\"), or omit the constraint.");
}

ToolParseResult parse_tool_calls(ToolFormat format, const std::string& text) {
  switch (format) {
    case ToolFormat::kHermes: return parse_hermes(text);
    case ToolFormat::kHarmony: return parse_harmony(text);
    case ToolFormat::kDeepseekV4: return parse_dsv4_tool_calls(text);
    case ToolFormat::kNone: break;
  }
  ToolParseResult r;
  r.content = text;
  return r;
}

std::unique_ptr<ToolCallParser> make_tool_call_parser(ToolFormat format) {
  switch (format) {
    case ToolFormat::kHermes: return std::make_unique<HermesToolCallParser>();
    case ToolFormat::kHarmony: return std::make_unique<HarmonyToolCallParser>();
    case ToolFormat::kDeepseekV4: return make_dsv4_tool_call_parser();
    case ToolFormat::kNone: break;
  }
  return nullptr;
}

std::string make_tool_call_id() {
  thread_local std::mt19937_64 gen{std::random_device{}()};
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(gen()));
  return std::string("chatcmpl-tool-") + buf;
}

ojson tool_calls_json(const std::vector<ParsedToolCall>& calls, bool parallel) {
  ojson out = ojson::array();
  for (const ParsedToolCall& c : calls) {
    ojson fn = ojson::object();
    fn["name"] = c.name;
    fn["arguments"] = c.arguments;
    ojson tc = ojson::object();
    tc["id"] = make_tool_call_id();
    tc["type"] = "function";
    tc["function"] = std::move(fn);
    out.push_back(std::move(tc));
    if (!parallel) break;
  }
  return out;
}

size_t hermes_content_holdback_bytes() { return kOpen.size() - 1; }

StreamTextFilter::StreamTextFilter(std::shared_ptr<const std::vector<std::string>> strip)
    : strip_(std::move(strip)) {}

std::string StreamTextFilter::push(const std::string& fragment, bool final) {
  if (!strip_ || strip_->empty()) return fragment;
  held_ += fragment;
  size_t hold = 0;
  for (const std::string& sp : *strip_) {
    if (sp.empty()) continue;
    for (size_t p = held_.find(sp); p != npos; p = held_.find(sp, p)) held_.erase(p, sp.size());
  }
  if (!final)
    for (const std::string& sp : *strip_)
      if (!sp.empty()) hold = std::max(hold, partial_overlap(held_, 0, sp));
  std::string out = held_.substr(0, held_.size() - hold);
  held_.erase(0, held_.size() - hold);
  return out;
}

ToolStream::ToolStream(ToolFormat format, bool parallel,
                       std::shared_ptr<const std::vector<std::string>> strip)
    : parser_(make_tool_call_parser(format)), filter_(std::move(strip)), parallel_(parallel) {}

ToolStreamDelta ToolStream::push(const std::string& new_text, bool final) {
  ToolStreamDelta d;
  text_ += new_text;
  std::string content;
  if (parser_) {
    for (ToolParseEvent& e : parser_->feed(text_, final)) {
      if (e.kind == ToolParseEvent::kText) {
        content += e.text;
        continue;
      }
      if (e.kind == ToolParseEvent::kCallEnd) continue;  // a chunk has no end marker for a call
      if (!parallel_ && e.index != 0) continue;
      json entry = json::object();
      if (e.kind == ToolParseEvent::kCallStart) {
        entry["id"] = make_tool_call_id();
        entry["type"] = "function";
        entry["index"] = e.index;
        entry["function"] = {{"name", std::move(e.text)}};
        ++calls_sent_;
      } else {
        entry["index"] = e.index;
        entry["function"] = {{"arguments", std::move(e.text)}};
      }
      if (d.tool_calls.is_null()) d.tool_calls = json::array();
      d.tool_calls.push_back(std::move(entry));
    }
  } else {
    content = new_text;
  }
  d.content = filter_.push(content, final);
  return d;
}

// --- Forced tool choice -------------------------------------------

namespace {

// vLLM _params_or_empty_object: missing, null or empty parameters still
// constrain the arguments to a JSON object.
ojson params_or_empty_object(const ojson& fn) {
  auto it = fn.find("parameters");
  if (it == fn.end() || it->is_null() || it->empty())
    return ojson{{"type", "object"}, {"properties", ojson::object()}};
  return *it;
}

// One element of a "required" reply: {"name": STRING, "parameters": OBJECT |
// null | absent} (vLLM validates it as a FunctionDefinition).
bool read_required_element(const ojson& e, ParsedToolCall* out) {
  if (!e.is_object()) return false;
  auto name = e.find("name");
  if (name == e.end() || !name->is_string()) return false;
  auto params = e.find("parameters");
  if (params != e.end() && !params->is_object() && !params->is_null()) return false;
  out->name = name->get<std::string>();
  out->arguments.clear();
  py_dump(params == e.end() ? ojson() : *params, out->arguments);
  return true;
}

bool only_whitespace(const std::string& s) {
  // Python's str.strip() set for ASCII: space, \t, \n, \v, \f, \r.
  return s.find_first_not_of(" \t\n\v\f\r") == npos;
}

json forced_entry(int index, const std::string& name, const std::string& arguments) {
  json fn = {{"name", name}, {"arguments", arguments}};
  return json{{"id", make_tool_call_id()}, {"type", "function"}, {"index", index},
              {"function", std::move(fn)}};
}

}  // namespace

ojson forced_tool_schema(const ChatCompletionRequest& r) {
  if (r.tool_choice == ToolChoice::kNamed) {
    for (const auto& t : r.tools)
      if (t["function"]["name"].get<std::string>() == r.tool_choice_name)
        return params_or_empty_object(t["function"]);
    // from_json already matched the name against `tools`.
    throw std::invalid_argument("Tool '" + r.tool_choice_name + "' has not been passed in `tools`.");
  }
  ojson any_of = ojson::array();
  ojson defs = ojson::object();
  for (const auto& t : r.tools) {
    const ojson& fn = t["function"];
    const std::string name = fn["name"].get<std::string>();
    ojson params = params_or_empty_object(fn);
    if (auto d = params.find("$defs"); d != params.end()) {
      if (!d->is_object())
        throw std::invalid_argument("`$defs` in the parameters of tool '" + name +
                                    "' must be an object.");
      for (auto it = d->begin(); it != d->end(); ++it) {
        auto seen = defs.find(it.key());
        if (seen != defs.end() && *seen != it.value())
          throw std::invalid_argument("Tool definition '" + it.key() +
                                      "' has multiple schemas, which is not supported.");
        defs[it.key()] = it.value();
      }
      params.erase("$defs");
    }
    ojson props = ojson::object();
    props["name"] = ojson{{"type", "string"}, {"enum", ojson::array({name})}};
    props["parameters"] = std::move(params);
    ojson one = ojson::object();
    one["properties"] = std::move(props);
    one["required"] = ojson::array({"name", "parameters"});
    any_of.push_back(std::move(one));
  }
  ojson schema = ojson::object();
  schema["type"] = "array";
  schema["minItems"] = 1;
  schema["items"] = ojson{{"type", "object"}, {"anyOf", std::move(any_of)}};
  if (!r.parallel_tool_calls) schema["maxItems"] = 1;
  if (!defs.empty()) schema["$defs"] = std::move(defs);
  return schema;
}

GrammarSpec forced_tool_grammar(const ChatCompletionRequest& r) {
  GrammarSpec g;
  g.kind = GrammarSpec::Kind::kJsonSchema;
  g.text = forced_tool_schema(r).dump();
  return g;
}

ToolParseResult parse_forced_tool_calls(ToolChoice choice, const std::string& name,
                                        const std::string& text) {
  ToolParseResult r;  // content stays ""
  if (choice == ToolChoice::kNamed) {
    if (!only_whitespace(text)) r.calls.push_back({name, text});
    return r;
  }
  const ojson j = ojson::parse(text, nullptr, /*allow_exceptions=*/false);
  if (!j.is_array()) return r;
  for (const auto& e : j) {
    ParsedToolCall c;
    if (!read_required_element(e, &c)) {
      r.calls.clear();  // vLLM validates the whole list: one bad element, no call
      return r;
    }
    r.calls.push_back(std::move(c));
  }
  return r;
}

ForcedToolStream::ForcedToolStream(ToolChoice choice, std::string name, bool parallel)
    : choice_(choice), name_(std::move(name)), parallel_(parallel) {}

ToolStreamDelta ForcedToolStream::push(const std::string& new_text, bool /*final*/) {
  ToolStreamDelta out;
  if (choice_ == ToolChoice::kNamed) {
    if (new_text.empty()) return out;
    json entry;
    if (calls_sent_ == 0) {
      entry = forced_entry(0, name_, new_text);
      calls_sent_ = 1;
    } else {
      entry = json{{"index", 0}, {"function", json{{"arguments", new_text}}}};
    }
    out.tool_calls = json::array({std::move(entry)});
    return out;
  }
  // required: find the elements of the top-level array that closed in new_text.
  text_ += new_text;
  for (; pos_ < text_.size() && !done_; ++pos_) {
    const char ch = text_[pos_];
    if (in_string_) {
      if (escaped_) escaped_ = false;
      else if (ch == '\\') escaped_ = true;
      else if (ch == '"') in_string_ = false;
      continue;
    }
    if (ch == '"') {
      if (depth_ == 0) done_ = true;  // not an array
      else in_string_ = true;
    } else if (ch == '{' || ch == '[') {
      if ((depth_ == 0 && ch != '[') || (depth_ == 1 && ch != '{')) {
        done_ = true;  // not an array of objects: the non-streaming route has no call either
        break;
      }
      if (depth_ == 1) elem_start_ = pos_;
      ++depth_;
    } else if (ch == '}' || ch == ']') {
      --depth_;
      if (depth_ <= 0) {
        done_ = true;  // the array closed
      } else if (depth_ == 1) {
        const ojson e = ojson::parse(text_.begin() + static_cast<std::ptrdiff_t>(elem_start_),
                                     text_.begin() + static_cast<std::ptrdiff_t>(pos_ + 1),
                                     nullptr, /*allow_exceptions=*/false);
        ParsedToolCall c;
        if (read_required_element(e, &c)) {
          if (parallel_ || index_ == 0) {
            if (out.tool_calls.is_null()) out.tool_calls = json::array();
            out.tool_calls.push_back(forced_entry(index_, c.name, c.arguments));
            ++calls_sent_;
          }
          ++index_;
        } else {
          done_ = true;  // the non-streaming route rejects the whole array
        }
      }
    }
  }
  return out;
}

std::string python_json_dumps(const ojson& value) {
  std::string out;
  py_dump(value, out);
  return out;
}

void strip_special_texts(std::string& s, const std::vector<std::string>& specials,
                         const std::vector<std::string>& keep) {
  for (const std::string& sp : specials) {
    if (sp.empty() || std::find(keep.begin(), keep.end(), sp) != keep.end()) continue;
    for (size_t p = s.find(sp); p != npos; p = s.find(sp, p)) s.erase(p, sp.size());
  }
}

}  // namespace server
}  // namespace tnd
